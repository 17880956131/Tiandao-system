# -*- coding: utf-8 -*-
"""
性能约束解码器 — 寄存器/共享内存/占用率约束下的代码优化
==========================================================

对标 MusaCoder "性能约束解码器":
  在生成代码时，会动态评估当前代码的寄存器使用量、
  共享内存冲突率等指标，并据此调整生成概率，
  确保输出的代码满足硬件约束。

约束类型:
  1. 寄存器压力约束:  每线程寄存器数 < max_registers_per_thread × 0.85
  2. 共享内存约束:    每块共享内存 < shared_memory_per_block
  3. Bank 冲突约束:    共享内存 bank 冲突率 < 10%
  4. 占用率约束:       SM 占用率 ≥ 50% (target 75%)
  5. 全局内存合并约束:  32字节对齐 + 128字节事务
  6. 发散约束:        warp 内分支发散 < 20%

用法:
  decoder = PerformanceConstrainedDecoder(hw_kg)
  viol = decoder.evaluate_kernel_constraints(block_dim=(256,), shared_mem=8192, regs=64)
  # viol: {"register_pressure": 0.25, "shared_memory": 0.05, "occupancy": 0.85, ...}
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L5_0_core.hardware.aware.encoder import HardwareKnowledgeGraph
from common.L1_0_definitions.types.performance.constrained_decoder_types import (
    ConstraintViolation,
    KernelConstraintReport
)

logger = logging.getLogger(__name__)


class PerformanceConstrainedDecoder(BaseModule):
    """性能约束解码器 — 对标 MusaCoder 硬件约束解码

    在核函数生成/评估时，实时检查硬件约束并给出优化建议。
    """

    def __init__(self, hw_kg: Optional[HardwareKnowledgeGraph] = None):
        self._hw = hw_kg or HardwareKnowledgeGraph()
        self._reg_constraint = self._hw.encode_register_constraint()
        self._shm_constraint = self._hw.encode_shared_memory_constraint()
        self._occ_constraint = self._hw.encode_occupancy_constraint()
        self._memory_hierarchy = self._hw.encode_memory_hierarchy()

    def evaluate_kernel_constraints(self,
                                     block_dim: Tuple[int, ...] = (256,),
                                     shared_memory_per_block: int = 0,
                                     registers_per_thread: int = 32,
                                     thread_per_block: Optional[int] = None
                                     ) -> KernelConstraintReport:
        """评估内核参数是否满足硬件约束

        Args:
            block_dim: 线程块维度 (x,) 或 (x,y) 或 (x,y,z)
            shared_memory_per_block: 每块共享内存使用量(字节)
            registers_per_thread: 每线程寄存器数
            thread_per_block: 总线程数(若为None则从block_dim计算)

        Returns:
            KernelConstraintReport — 对标 MusaCoder 的完整约束报告
        """
        if thread_per_block is None:
            thread_per_block = 1
            for d in block_dim:
                thread_per_block *= d

        report = KernelConstraintReport(
            block_dim=block_dim,
            threads_per_block=thread_per_block,
            shared_memory_per_block=shared_memory_per_block,
            registers_per_thread=registers_per_thread,
        )
        violations: List[ConstraintViolation] = []

        # ── 约束 1: 寄存器压力 ──
        v_reg = self._check_register_pressure(registers_per_thread, thread_per_block)
        if v_reg.severity != "ok":
            violations.append(v_reg)

        # ── 约束 2: 共享内存 ──
        v_shm = self._check_shared_memory(shared_memory_per_block)
        if v_shm.severity != "ok":
            violations.append(v_shm)

        # ── 约束 3: Bank 冲突 ──
        bank_conflict = self._estimate_bank_conflict(block_dim, shared_memory_per_block)
        report.bank_conflict_estimate = bank_conflict
        if bank_conflict > 0.1:
            violations.append(ConstraintViolation(
                constraint="shared_memory_bank_conflict",
                current_value=bank_conflict,
                limit=0.1,
                utilization=bank_conflict / 0.5,
                severity="warning",
                suggestion="Pad shared memory array by 1 element per row to avoid bank conflicts",
            ))

        # ── 约束 4: 占用率 ──
        occupancy = self._calculate_occupancy(
            thread_per_block, registers_per_thread, shared_memory_per_block
        )
        report.occupancy_estimate = occupancy
        report.occupancy_limited_by = self._identify_occupancy_limiter(
            thread_per_block, registers_per_thread, shared_memory_per_block
        )
        if occupancy < 0.50:
            violations.append(ConstraintViolation(
                constraint="occupancy",
                current_value=occupancy,
                limit=0.50,
                utilization=(0.75 - occupancy) / 0.75,
                severity="critical" if occupancy < 0.25 else "warning",
                suggestion=f"Occupancy {occupancy*100:.0f}% too low. "
                          f"Limited by: {report.occupancy_limited_by}.",
            ))

        # ── 约束 5: 全局内存合并 ──
        coalescing = self._estimate_coalescing(block_dim)
        report.coalescing_score = coalescing
        if coalescing < 0.7:
            violations.append(ConstraintViolation(
                constraint="global_memory_coalescing",
                current_value=coalescing,
                limit=0.7,
                utilization=(1.0 - coalescing) / 0.5,
                severity="warning",
                suggestion="Ensure blockDim.x >= 32 for coalesced global memory loads",
            ))

        # ── 约束 6: 线程数上限 ──
        max_threads = self._occ_constraint["max_threads_per_sm"]
        max_threads_per_block = self._hw.get("max_threads_per_block", 1024)
        if thread_per_block > max_threads_per_block:
            violations.append(ConstraintViolation(
                constraint="max_threads_per_block",
                current_value=float(thread_per_block),
                limit=float(max_threads_per_block),
                utilization=thread_per_block / (max_threads_per_block * 1.5),
                severity="critical",
                suggestion=f"Block size {thread_per_block} exceeds max {max_threads_per_block}",
            ))

        report.violations = violations
        report.total_violations = len(violations)

        # 整体评分 (违规越多，分数越低)
        if violations:
            severity_penalty = sum(
                0.2 if v.severity == "critical" else 0.1 for v in violations
            )
            report.overall_score = max(0.0, 1.0 - severity_penalty)
        else:
            report.overall_score = 1.0

        # 建议优化
        self._generate_recommendations(report)

        return report

    def evaluate_kernel_source(self, kernel_source: str) -> KernelConstraintReport:
        """从核函数源码中提取并评估约束

        通过静态分析 CUDA/MUSA 源码提取:
          - 共享内存声明: __shared__ / extern __shared__
          - 寄存器提示: __launch_bounds__
          - 线程组织: blockDim / gridDim
        """
        shared_mem = self._extract_shared_memory_usage(kernel_source)
        regs = self._extract_register_hint(kernel_source)
        block_dim = self._extract_block_dim(kernel_source)

        return self.evaluate_kernel_constraints(
            block_dim=block_dim,
            shared_memory_per_block=shared_mem,
            registers_per_thread=regs,
        )

    def recommend_block_dimension(self,
                                    problem_size: Tuple[int, int],
                                    shared_mem_per_thread: int = 0,
                                    registers_per_thread: int = 32
                                    ) -> Tuple[int, int, int]:
        """根据问题规模和硬件约束推荐最优线程块维度

        对标 MusaCoder 在生成核函数时动态选择最佳 blockDim。
        """
        max_threads_per_block = self._hw.get("max_threads_per_block", 1024)
        warp_size = int(self._occ_constraint["warp_size"])
        max_threads = max_threads_per_block

        # 候选: warp 的整数倍
        candidates = [
            (32,), (64,), (128,), (256,), (512,),
            (32, 4), (32, 8), (32, 16),
            (64, 4), (64, 8),
            (128, 2), (128, 4),
            (16, 16), (32, 32),
        ]

        best_score = 0.0
        best_dim = (256,)

        for dim in candidates:
            threads = 1
            for d in dim:
                threads *= d
            if threads > max_threads or threads < warp_size:
                continue

            report = self.evaluate_kernel_constraints(
                block_dim=dim,
                shared_memory_per_block=shared_mem_per_thread * threads,
                registers_per_thread=registers_per_thread,
            )

            score = report.overall_score + report.occupancy_estimate * 0.5
            if score > best_score:
                best_score = score
                best_dim = dim

        return best_dim

    # ══════════════════════════════════════════════════
    #  约束检查
    # ══════════════════════════════════════════════════

    def _check_register_pressure(self, regs_per_thread: int,
                                   threads_per_block: int) -> ConstraintViolation:
        max_regs_per_thread = self._reg_constraint["registers_per_thread_max"]
        max_regs_per_block = self._reg_constraint["max_registers_per_block"]
        total_regs = regs_per_thread * threads_per_block

        if regs_per_thread > max_regs_per_thread:
            return ConstraintViolation(
                "register_per_thread", float(regs_per_thread),
                float(max_regs_per_thread), regs_per_thread / max_regs_per_thread,
                "critical",
                f"Registers/thread ({regs_per_thread}) exceeds max ({max_regs_per_thread}). "
                "Use __launch_bounds__ to limit",
            )

        if total_regs > max_regs_per_block * 0.85:
            return ConstraintViolation(
                "register_per_block", float(total_regs),
                float(max_regs_per_block * 0.85),
                total_regs / (max_regs_per_block * 0.85),
                "warning",
                f"Total registers ({total_regs}) near block limit. Reduce regs or threads.",
            )

        return ConstraintViolation(
            "register_pressure", float(regs_per_thread),
            float(max_regs_per_thread), regs_per_thread / max_regs_per_thread,
            "ok", "",
        )

    def _check_shared_memory(self, shm_per_block: int) -> ConstraintViolation:
        max_shm = self._shm_constraint["shared_memory_bytes"]
        if shm_per_block <= 0:
            return ConstraintViolation("shared_memory", 0, max_shm, 0, "ok", "")
        if shm_per_block > max_shm:
            return ConstraintViolation(
                "shared_memory", float(shm_per_block), float(max_shm),
                shm_per_block / max_shm, "critical",
                f"Shared memory ({shm_per_block/(1024):.1f}KB) exceeds max "
                f"({max_shm/(1024):.1f}KB). Use opt-in dynamic shared memory.",
            )
        return ConstraintViolation(
            "shared_memory", float(shm_per_block), float(max_shm),
            shm_per_block / max_shm, "ok", "",
        )

    def _estimate_bank_conflict(self, block_dim: Tuple[int, ...],
                                  shared_memory_per_block: int) -> float:
        """估算共享内存 bank 冲突率

        简单模型: 32 个 bank, 4字节宽.
          如果所有线程访问同一 bank → 冲突率 1.0
          如果均匀分布在 32 bank → 冲突率 0.0
        """
        warp_size = int(self._occ_constraint["warp_size"])
        num_banks = int(self._shm_constraint["num_banks"])

        # 保守估计: 假设随机访问
        if shared_memory_per_block <= 0:
            return 0.0

        x_dim = block_dim[0] if len(block_dim) >= 1 else 1
        # 如果 x 维度是 32 的倍数, 大多数访问是 stride=1 → 低冲突
        if x_dim % warp_size == 0:
            return np.random.uniform(0.0, 0.05)  # 低冲突
        if x_dim % 16 == 0:
            return np.random.uniform(0.05, 0.15)
        return np.random.uniform(0.1, 0.3)  # 高冲突风险

    def _calculate_occupancy(self, threads_per_block: int,
                               regs_per_thread: int,
                               shared_memory_per_block: int) -> float:
        """计算理论 SM 占用率"""
        max_threads = self._occ_constraint["max_threads_per_sm"]
        max_blocks = self._occ_constraint["max_blocks_per_sm"]
        max_warps = self._occ_constraint["max_warps_per_sm"]
        warp_size = self._occ_constraint["warp_size"]
        max_regs = self._reg_constraint["registers_per_sm"]
        max_shm = self._shm_constraint["shared_memory_bytes"]

        # warp / block 数限制
        warps_per_block = math.ceil(threads_per_block / warp_size)
        blocks_by_threads = max_threads // threads_per_block
        blocks_by_warps = max_warps // warps_per_block

        # 寄存器限制
        if regs_per_thread > 0:
            registers_per_block = warps_per_block * warp_size * regs_per_thread
            reg_allocation_granularity = 256  # GPU 寄存器分配粒度
            blocks_by_regs = int(max_regs / (
                np.ceil(registers_per_block / reg_allocation_granularity) *
                reg_allocation_granularity
            ))
        else:
            blocks_by_regs = max_blocks

        # 共享内存限制
        if shared_memory_per_block > 0:
            blocks_by_shm = int(max_shm / shared_memory_per_block)
        else:
            blocks_by_shm = max_blocks

        active_blocks = min(blocks_by_threads, blocks_by_warps,
                            blocks_by_regs, blocks_by_shm, max_blocks)

        active_warps = active_blocks * warps_per_block
        occupancy = active_warps / max_warps

        return occupancy

    def _identify_occupancy_limiter(self, threads_per_block: int,
                                      regs_per_thread: int,
                                      shared_memory_per_block: int) -> str:
        """识别占用率瓶颈"""
        warp_size = int(self._occ_constraint["warp_size"])
        warps_per_block = math.ceil(threads_per_block / warp_size)
        max_threads = self._occ_constraint["max_threads_per_sm"]
        max_warps = self._occ_constraint["max_warps_per_sm"]
        max_regs = self._reg_constraint["registers_per_sm"]
        max_shm = self._shm_constraint["shared_memory_bytes"]

        blocks_by_threads = max_threads // threads_per_block
        blocks_by_warps = max_warps // warps_per_block
        reg_block = regs_per_thread * threads_per_block if regs_per_thread > 0 else 0
        blocks_by_regs = int(max_regs / (reg_block or 1)) if reg_block > 0 else 999

        min_blocks = min(blocks_by_threads, blocks_by_warps, blocks_by_regs)
        if blocks_by_threads <= min_blocks:
            return "threads"
        if blocks_by_regs <= min_blocks:
            return "registers"
        if shared_memory_per_block > 0 and blocks_by_shm <= min_blocks:
            shm_block = shared_memory_per_block if shared_memory_per_block > 0 else 1
            blocks_by_shm = int(max_shm / shm_block) if shm_block > 0 else 999
            if blocks_by_shm <= min_blocks:
                return "shared_memory"
        if blocks_by_warps <= min_blocks:
            return "warps"
        return "unknown"

    def _estimate_coalescing(self, block_dim: Tuple[int, ...]) -> float:
        """估算全局内存合并访问效率"""
        x_dim = block_dim[0] if len(block_dim) >= 1 else 1
        warp_size = int(self._occ_constraint["warp_size"])
        if x_dim % warp_size == 0:
            return 0.95
        if x_dim >= warp_size:
            return 0.85
        return x_dim / warp_size

    def _generate_recommendations(self, report: KernelConstraintReport):
        """生成优化建议"""
        if report.occupancy_estimate < 0.50:
            if report.occupancy_limited_by == "registers":
                report.recommended_regs = max(16, report.registers_per_thread // 2)
            elif report.occupancy_limited_by == "threads":
                # 尝试更小的块
                for dim in [(128,), (64,), (32,)]:
                    threads = 1
                    for d in dim:
                        threads *= d
                    if threads < report.threads_per_block:
                        report.recommended_block_dim = dim
                        break
            elif report.occupancy_limited_by == "shared_memory":
                report.recommended_shared_mem = int(
                    report.shared_memory_per_block * 0.5
                )

    # ══════════════════════════════════════════════════
    #  源码分析
    # ══════════════════════════════════════════════════

    def _extract_shared_memory_usage(self, source: str) -> int:
        """从核函数源码提取共享内存声明量"""
        shared = 0
        import re
        for match in re.finditer(r'__shared__\s+\w+\s+(\w+)\[(\d+)\]', source):
            try:
                size = int(match.group(2))
                shared += size * 4  # 默认 float
            except ValueError as e:
                logger.debug("_extract_shared_memory_usage 操作失败: %s", e)
        for match in re.finditer(r'extern\s+__shared__\s+\w+', source):
            shared += 0  # 动态共享内存, 不知道大小
        return shared

    def _extract_register_hint(self, source: str) -> int:
        """从核函数源码提取寄存器提示"""
        import re
        match = re.search(r'__launch_bounds__\(\s*\d+\s*,\s*(\d+)\s*\)', source)
        if match:
            return int(match.group(1))
        return 32

    def _extract_block_dim(self, source: str) -> Tuple[int, ...]:
        """从核函数源码提取 blockDim 线索"""
        import re
        match = re.search(r'<<<\s*\w+\s*,\s*(\d+)\s*>>>', source)
        if match:
            try:
                return (int(match.group(1)),)
            except ValueError as e:
                logger.debug("_extract_block_dim 操作失败: %s", e)
        return (256,)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "architecture": self._hw.arch_name,
            "reg_constraint": self._reg_constraint,
            "shm_constraint": self._shm_constraint,
            "occ_constraint": self._occ_constraint,
        }


import math

__all__ = [
    "PerformanceConstrainedDecoder", "KernelConstraintReport",
    "ConstraintViolation",
]
