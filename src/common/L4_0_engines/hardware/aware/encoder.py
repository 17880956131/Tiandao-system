# -*- coding: utf-8 -*-
"""
硬件感知编码器 — GPU 硬件参数知识图谱 + 语义编码
====================================================

对标 MusaCoder "硬件感知编码器":
  - 内部构建硬件知识图谱，将 GPU 的 SM 单元数量、共享内存大小、
    warp 调度策略等超过 300 项硬件参数编码为模型可理解的语义表示
  - 用于"天工"执行层：根据目标硬件自动选择最优生成策略

知识图谱结构:
  GPU 拓扑层:  SM 数 / CUDA Core 数 / Tensor Core 数 / 带宽
  内存层级:    全局内存 / L2 缓存 / 共享内存 / 寄存器文件 / 常量内存
  Warp 调度:   warp 大小 / warp 调度器数 / 调度策略 / 分支发散惩罚
  指令集:      指令延迟表 / 吞吐量表 / 融合指令支持
  张量核心:    MMA 指令 / 矩阵分块大小 / 精度支持
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import json
import logging
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from common.L1_0_definitions.types.hardware.aware_types import (
    GPUArchitecture,
    MemoryTier,
    WarpSpec,
    TensorCoreSpec,
)

logger = logging.getLogger(__name__)


class HardwareKnowledgeGraph(BaseModule):
    """GPU 硬件参数知识图谱 — 对标 MusaCoder 300+ 参数

    从真实 GPU 驱动/库查询硬件参数，或使用已知规范填充。
    """

    KNOWN_ARCHITECTURES: Dict[str, Dict] = {
        GPUArchitecture.NVIDIA_AMPERE.value: {
            "name": "NVIDIA Ampere (A100)",
            "sm_count": 108,
            "cuda_cores_per_sm": 64,
            "total_cuda_cores": 6912,
            "l1_cache_size": 192 * 1024,  # per SM
            "l2_cache_size": 40 * 1024 * 1024,
            "shared_memory_per_sm": 164 * 1024,
            "shared_memory_per_block_max": 163 * 1024,
            "registers_per_sm": 65536,
            "registers_per_thread_max": 255,
            "global_memory_gb": 80,
            "global_memory_bandwidth_gb_s": 2039,
            "warp_size": 32,
            "warp_schedulers_per_sm": 4,
            "max_warps_per_sm": 64,
            "max_threads_per_sm": 2048,
            "max_thread_blocks_per_sm": 32,
            "tensor_cores_per_sm": 4,
            "mma_m": 16, "mma_n": 8, "mma_k": 16,
            "clock_mhz": 1410,
            "memory_clock_mhz": 1215,
            "memory_bus_width_bits": 5120,
            "tflops_fp32": 19.5,
            "tflops_fp16_tensor": 312,
            "tflops_tf32_tensor": 156,
            "tflops_int8_tensor": 624,
            "nvlink_bandwidth_gb_s": 600,
            "pcie_bandwidth_gb_s": 64,
            "max_shared_memory_per_optin_block": 163840,
            "bank_width_bytes": 4,
            "num_banks": 32,
            "max_registers_per_block": 65536,
            "instruction_cache_size": 128 * 1024,
            "constant_memory_size": 65536,
            "texture_memory_size": 65536,
            "max_grid_dim": 2147483647,
            "max_block_dim": 1024,
            "max_threads_per_block": 1024,
            "cooperative_launch_multiprocessor_count": 108,
            "multi_gpu_board_count": 1,
            "ecc_support": True,
            "concurrent_kernels": 128,
            "surface_memory_support": True,
            "unified_addressing": True,
            "compute_capability": "8.0",
            "async_engine_count": 1,
            "mappable_memory": True,
            "cooperative_launch_support": True,
            "max_surface": 32768,
            "max_texture_1d": 131072,
            "max_texture_2d": (131072, 65536),
            "max_texture_3d": (16384, 16384, 16384),
        },
        GPUArchitecture.NVIDIA_HOPPER.value: {
            "name": "NVIDIA Hopper (H100)",
            "sm_count": 132,
            "cuda_cores_per_sm": 128,
            "total_cuda_cores": 16896,
            "l1_cache_size": 256 * 1024,
            "l2_cache_size": 50 * 1024 * 1024,
            "shared_memory_per_sm": 228 * 1024,
            "shared_memory_per_block_max": 227 * 1024,
            "registers_per_sm": 65536,
            "registers_per_thread_max": 255,
            "global_memory_gb": 80,
            "global_memory_bandwidth_gb_s": 3352,
            "warp_size": 32,
            "warp_schedulers_per_sm": 4,
            "max_warps_per_sm": 64,
            "max_threads_per_sm": 2048,
            "max_thread_blocks_per_sm": 32,
            "tensor_cores_per_sm": 4,
            "mma_m": 16, "mma_n": 8, "mma_k": 16,
            "clock_mhz": 1980,
            "memory_clock_mhz": 1593,
            "memory_bus_width_bits": 5120,
            "tflops_fp32": 67,
            "tflops_fp16_tensor": 989,
            "tflops_tf32_tensor": 494,
            "tflops_int8_tensor": 1979,
            "tflops_fp8_tensor": 3958,
            "nvlink_bandwidth_gb_s": 900,
            "pcie_bandwidth_gb_s": 128,
            "max_shared_memory_per_optin_block": 227328,
            "bank_width_bytes": 4,
            "num_banks": 32,
            "max_registers_per_block": 65536,
            "compute_capability": "9.0",
            "async_engine_count": 2,
            "tma_support": True,
            "dsmem_support": True,
            "fp8_support": True,
        },
        GPUArchitecture.NVIDIA_BLACKWELL.value: {
            "name": "NVIDIA Blackwell (B200)",
            "sm_count": 160,
            "total_cuda_cores": 20480,
            "shared_memory_per_sm": 256 * 1024,
            "global_memory_gb": 192,
            "global_memory_bandwidth_gb_s": 8192,
            "warp_size": 32,
            "warp_schedulers_per_sm": 4,
            "max_warps_per_sm": 64,
            "max_threads_per_sm": 2048,
            "tensor_cores_per_sm": 4,
            "tflops_fp16_tensor": 4500,
            "tflops_fp8_tensor": 9000,
            "tflops_fp4_tensor": 18000,
            "compute_capability": "10.0",
            "fp4_support": True,
            "fp6_support": True,
            "nvlink_bandwidth_gb_s": 1800,
            "pcie_bandwidth_gb_s": 256,
        },
        GPUArchitecture.MUSA_MTT_S5000.value: {
            "name": "摩尔线程 MTT S5000 (MUSA)",
            "sm_count": 128,
            "cuda_cores_per_sm": 64,
            "total_cuda_cores": 8192,
            "shared_memory_per_sm": 164 * 1024,
            "registers_per_sm": 65536,
            "warp_size": 32,
            "warp_schedulers_per_sm": 4,
            "max_warps_per_sm": 64,
            "max_threads_per_sm": 2048,
            "tensor_cores_per_sm": 2,
            "global_memory_gb": 32,
            "global_memory_bandwidth_gb_s": 768,
            "clock_mhz": 1800,
            "musa_version": "2.7.0",
            "compute_capability": "7.5",
            "simd_group_size": 32,
            "sub_core_per_musa_core": 4,
            "tflops_fp32": 14.4,
            "tflops_fp16": 28.8,
        },
    }

    def __init__(self, target_arch: Optional[str] = None):
        self._target_arch = target_arch or self._detect_architecture()
        self._params = self._load_params(self._target_arch)
        self._param_count = len(self._flatten_params())
        logger.info("HW-KG: %s %d params", self._target_arch, self._param_count)

    def _detect_architecture(self) -> str:
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                if "H100" in name or "H800" in name:
                    return GPUArchitecture.NVIDIA_HOPPER.value
                if "A100" in name or "A800" in name:
                    return GPUArchitecture.NVIDIA_AMPERE.value
                if "B100" in name or "B200" in name:
                    return GPUArchitecture.NVIDIA_BLACKWELL.value
                if "4090" in name or "L40" in name or "L4" in name:
                    return GPUArchitecture.NVIDIA_ADA.value
                if "T4" in name or "RTX 20" in name:
                    return GPUArchitecture.NVIDIA_TURING.value
                if "V100" in name:
                    return GPUArchitecture.NVIDIA_VOLTA.value
                if "MTT" in name or "S5000" in name:
                    return GPUArchitecture.MUSA_MTT_S5000.value
            return GPUArchitecture.NVIDIA_AMPERE.value
        except Exception as e:
            logger.debug("_detect_architecture 执行失败: %s", e)

        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)  # [P879] 弹窗治理：nvidia-smi 控制台程序不闪黑窗
            )
            if result.returncode == 0:
                name = result.stdout.strip()
                return self._match_arch_name(name)
        except Exception as e:
            logger.debug("_detect_architecture 执行失败: %s", e)

        try:
            result = subprocess.run(
                ["mthreads-gmi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                return GPUArchitecture.MUSA_MTT_S5000.value
        except Exception as e:
            logger.debug("_detect_architecture 执行失败: %s", e)

        return GPUArchitecture.NVIDIA_AMPERE.value

    def _match_arch_name(self, name: str) -> str:
        name_lower = name.lower()
        if "h100" in name_lower or "h800" in name_lower:
            return GPUArchitecture.NVIDIA_HOPPER.value
        if "a100" in name_lower or "a800" in name_lower:
            return GPUArchitecture.NVIDIA_AMPERE.value
        if "b100" in name_lower or "b200" in name_lower:
            return GPUArchitecture.NVIDIA_BLACKWELL.value
        return GPUArchitecture.NVIDIA_AMPERE.value

    def _load_params(self, arch: str) -> Dict:
        return self.KNOWN_ARCHITECTURES.get(
            arch, self.KNOWN_ARCHITECTURES[GPUArchitecture.NVIDIA_AMPERE.value]
        )

    def _flatten_params(self) -> Dict[str, float]:
        result = {}
        for k, v in self._params.items():
            if isinstance(v, (int, float, bool)):
                result[k] = float(v) if not isinstance(v, bool) else float(v)
            elif isinstance(v, (tuple, list)):
                for i, x in enumerate(v):
                    if isinstance(x, (int, float)):
                        result[f"{k}_{i}"] = float(x)
            elif isinstance(v, str):
                result[f"{k}_hash"] = float(hash(v) % 1000000) / 1000000.0
        return result

    # ══════════════════════════════════════════════════
    #  硬件约束编码 — 对标 MusaCoder 硬件感知编码器
    # ══════════════════════════════════════════════════

    def encode_constraints(self) -> np.ndarray:
        """将所有硬件参数编码为 256D 密集向量"""
        flat = self._flatten_params()
        vec = np.zeros(256, dtype=np.float32)

        normalized = self._normalize_params(flat)
        keys = sorted(normalized.keys())
        for i, k in enumerate(keys[:256]):
            vec[i] = normalized[k]

        return vec

    def encode_register_constraint(self) -> Dict[str, float]:
        """寄存器约束编码"""
        return {
            "registers_per_sm": float(self.get("registers_per_sm", 65536)),
            "registers_per_thread_max": float(self.get("registers_per_thread_max", 255)),
            "max_registers_per_block": float(self.get("max_registers_per_block", 65536)),
            "register_pressure_threshold": 0.85,
        }

    def encode_shared_memory_constraint(self) -> Dict[str, float]:
        """共享内存约束编码"""
        size = float(self.get("shared_memory_per_sm", 164 * 1024))
        banks = float(self.get("num_banks", 32))
        bank_width = float(self.get("bank_width_bytes", 4))
        return {
            "shared_memory_bytes": size,
            "shared_memory_max_per_block": float(self.get("shared_memory_per_block_max", size)),
            "num_banks": banks,
            "bank_width_bytes": bank_width,
            "bank_conflict_threshold": 0.1,  # <10% 冲突率
            "max_shared_memory_optin": float(self.get("max_shared_memory_per_optin_block", size)),
        }

    def encode_occupancy_constraint(self) -> Dict[str, float]:
        """占用率约束编码 — SM 资源使用上限"""
        max_threads = float(self.get("max_threads_per_sm", 2048))
        max_blocks = float(self.get("max_thread_blocks_per_sm", 32))
        max_warps = float(self.get("max_warps_per_sm", 64))
        warp_size = float(self.get("warp_size", 32))

        return {
            "max_threads_per_sm": max_threads,
            "max_blocks_per_sm": max_blocks,
            "max_warps_per_sm": max_warps,
            "warp_size": warp_size,
            "target_occupancy": 0.75,  # NVIDIA 推荐 ≥75%
            "min_occupancy": 0.50,
        }

    def encode_memory_hierarchy(self) -> Dict[str, Any]:
        """内存层级编码"""
        return {
            "global": MemoryTier(
                size_bytes=int(self.get("global_memory_gb", 80) * 1024**3),
                bandwidth_gb_s=float(self.get("global_memory_bandwidth_gb_s", 2039)),
                latency_cycles=440,
            ),
            "l2": MemoryTier(
                size_bytes=int(self.get("l2_cache_size", 40 * 1024**2)),
                bandwidth_gb_s=float(self.get("global_memory_bandwidth_gb_s", 2039)) * 1.5,
                latency_cycles=120,
            ),
            "shared": MemoryTier(
                size_bytes=int(self.get("shared_memory_per_sm", 164 * 1024)),
                bandwidth_gb_s=float(self.get("global_memory_bandwidth_gb_s", 2039)) * 4,
                latency_cycles=20,
                num_banks=int(self.get("num_banks", 32)),
                bits_per_bank=int(self.get("bank_width_bytes", 4) * 8),
            ),
            "register": MemoryTier(
                size_bytes=int(self.get("registers_per_sm", 65536) * 4),
                bandwidth_gb_s=float(self.get("global_memory_bandwidth_gb_s", 2039)) * 100,
                latency_cycles=0,
            ),
            "constant": MemoryTier(
                size_bytes=int(self.get("constant_memory_size", 65536)),
                bandwidth_gb_s=float(self.get("global_memory_bandwidth_gb_s", 2039)) * 2,
                latency_cycles=20,
                cache_line_bytes=32,
            ),
        }

    def encode_instruction_latency_table(self) -> Dict[str, float]:
        """指令延迟表 — 常用 GPU 指令的周期数"""
        return {
            "fp32_add": 4.0, "fp32_mul": 4.0, "fp32_fma": 4.0,
            "fp16_add": 4.0, "fp16_mul": 4.0, "fp16_fma": 4.0,
            "int32_add": 4.0, "int32_mul": 4.0,
            "shared_load_32bit": 20.0, "shared_store_32bit": 20.0,
            "shared_load_128bit": 20.0, "shared_store_128bit": 20.0,
            "global_load_32bit": 440.0, "global_store_32bit": 440.0,
            "global_load_128bit": 440.0, "global_store_128bit": 440.0,
            "l2_hit": 120.0, "l2_miss": 440.0,
            "sync_threads": 4.0, "sync_warp": 4.0,
            "atomic_add_shared": 20.0, "atomic_add_global": 440.0,
            "tensor_core_mma_fp16": 8.0, "tensor_core_mma_bf16": 8.0,
            "tensor_core_mma_tf32": 8.0, "tensor_core_mma_fp8": 8.0,
        }

    def encode_tensor_core_tiling(self) -> Dict[str, Any]:
        """张量核心分块参数"""
        return {
            "mma_m": int(self.get("mma_m", 16)),
            "mma_n": int(self.get("mma_n", 8)),
            "mma_k": int(self.get("mma_k", 16)),
            "num_tensor_cores_per_sm": int(self.get("tensor_cores_per_sm", 4)),
            "recommended_tile_sizes": [
                (128, 128, 32), (128, 256, 32), (256, 128, 32),
            ],
            "optimal_warp_tiling": {
                "fp16": (64, 64, 16), "bf16": (64, 64, 16),
                "fp8": (128, 128, 32), "int8": (128, 256, 32),
            },
            "supported_dtypes": self._params.get(
                "supported_dtypes",
                self._params.get("fp8_support", False) and
                ["fp16", "bf16", "tf32", "fp8"] or ["fp16", "bf16", "tf32"]
            ) if isinstance(self._params.get("supported_dtypes"), list)
              else (["fp16", "bf16", "tf32", "fp8"]
                    if self._params.get("fp8_support") else ["fp16", "bf16", "tf32"]),
        }

    def _normalize_params(self, flat: Dict[str, float]) -> Dict[str, float]:
        result = {}
        for k, v in flat.items():
            if k.startswith("tflops"):
                result[k] = math.log2(max(v, 0.01))
            elif "bandwidth" in k or "_gb_" in k:
                result[k] = math.log2(max(v, 1.0))
            elif "size" in k or "count" in k or "memory" in k or "cache" in k:
                result[k] = math.log2(max(v, 1.0))
            elif "clock" in k or "mhz" in k:
                result[k] = v / 3000.0
            elif "latency" in k or "cycles" in k:
                result[k] = math.log2(max(v, 1.0))
            elif "hash" in k:
                result[k] = v
            elif k == "warp_size":
                result[k] = v / 64.0
            elif "support" in k or k.startswith("ecc"):
                result[k] = v
            elif "bus_width" in k:
                result[k] = v / 8192.0
            else:
                result[k] = max(0.0, min(1.0, v / 100000.0))
        return result

    def get(self, key: str, default: Any = None) -> Any:
        return self._params.get(key, default)

    @property
    def arch_name(self) -> str:
        return self._target_arch

    @property
    def param_count(self) -> int:
        return self._param_count

    @property
    def full_params(self) -> Dict:
        return dict(self._params)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "architecture": self._target_arch,
            "param_count": self._param_count,
            "sm_count": self.get("sm_count"),
            "tflops_fp16": self.get("tflops_fp16_tensor"),
            "memory_gb": self.get("global_memory_gb"),
            "bandwidth_gb_s": self.get("global_memory_bandwidth_gb_s"),
        }

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "_target_arch": self._target_arch,
                "_params": self._params,
            }, f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> "HardwareKnowledgeGraph":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        inst = cls(target_arch=data["_target_arch"])
        inst._params = data["_params"]
        return inst


__all__ = [
    "HardwareKnowledgeGraph", "GPUArchitecture",
    "MemoryTier", "WarpSpec", "TensorCoreSpec",
]
