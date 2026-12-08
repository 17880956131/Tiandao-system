# -*- coding: utf-8 -*-
r"""
SystemOrchestratorParallelInitMixin — 系统编排器的异步并行初始化混入类

[P457] 从 system_orchestrator.py 拆分出异步并行初始化方法（控制主文件行数，P168 Mixin 模式）:
  - _parallel_phase_names      : 构建 阶段名 → 并行组索引 映射
  - _run_one_phase             : 执行单个初始化阶段（并行 worker，线程安全）
  - _run_parallel_phase_group  : 线程池并行执行一组无依赖阶段

设计：
  复用已有 ParallelInitSorter.parallel_sort_steps 做依赖排序/分批（确认组内无依赖），
  执行用 ThreadPoolExecutor（规避 sorter 内部 future.result(timeout=30) 硬编码对慢阶段的误伤）。
  仅并行 parallel_groups 中声明的、相互独立（无数据依赖、写不同属性）的阶段。
"""

from __future__ import annotations

import logging
from typing import Dict, List

from common.L1_0_definitions.types.orchestrator_types import OrchestratorReport

logger = logging.getLogger("SystemOrchestrator")


class SystemOrchestratorParallelInitMixin:
    """系统编排器异步并行初始化混入类（P457，P168 Mixin 拆分）"""

    # ── [P457] 异步并行初始化 — 复用 ParallelInitSorter 依赖排序，线程池并行 ──

    def _parallel_phase_names(self, groups, seq) -> Dict[str, int]:
        """构建 阶段名 → 并行组索引 映射（仅保留在 seq 且实际启用者）"""
        mapping: Dict[str, int] = {}
        for gi, grp in enumerate(groups):
            for nm in grp:
                if nm in seq:
                    mapping[nm] = gi
        return mapping

    def _run_one_phase(self, phase_name: str) -> OrchestratorReport:
        """执行单个初始化阶段（并行 worker 用，线程安全）"""
        handler = getattr(self, f"_phase_{phase_name}", None)
        if handler is None:
            return OrchestratorReport(
                phase=phase_name, status="skipped", elapsed_s=0.0,
                details={"reason": "unknown phase"},
            )
        try:
            return handler()
        except Exception as e:  # noqa: BLE001 — 并行阶段异常不回滚，收集到 report
            logger.exception("并行阶段 [%s] 失败: %s", phase_name, e)
            return OrchestratorReport(
                phase=phase_name, status=f"error: {str(e)[:60]}", elapsed_s=0.0,
            )

    def _run_parallel_phase_group(
        self,
        names: List[str],
        max_workers: int,
        phase_timeout: float,
    ) -> List[OrchestratorReport]:
        """并行执行一组无依赖初始化阶段，返回按 names 顺序排列的报告。

        复用 ParallelInitSorter.parallel_sort_steps 做依赖排序/分批（确认组内无依赖），
        执行用 ThreadPoolExecutor（规避 sorter 内部 30s 硬编码超时对慢阶段的误伤）。
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        steps = [
            {"method": nm, "attr": nm, "depends_on": [], "priority": 50,
             "timeout": phase_timeout, "retry": 1}
            for nm in names
        ]
        try:
            from common.L4_0_engines.infra.initialization.parallel.init.sorter import (
                parallel_sort_steps,
            )
            batches = parallel_sort_steps(steps, max_workers=max_workers)
        except Exception as e:  # noqa: BLE001 — 排序失败则退化为逐批串行（不崩溃）
            logger.warning("[P457] parallel_sort_steps 失败，退化为串行: %s", e)
            return [self._run_one_phase(nm) for nm in names]

        results: Dict[str, OrchestratorReport] = {}
        for batch in batches:
            step_names = [s.attr for s in batch.steps]
            if len(step_names) <= 1:
                results[step_names[0]] = self._run_one_phase(step_names[0])
                continue
            with ThreadPoolExecutor(
                max_workers=min(len(step_names), max_workers)
            ) as executor:
                futs = {executor.submit(self._run_one_phase, nm): nm for nm in step_names}
                for fut in as_completed(futs, timeout=None):
                    nm = futs[fut]
                    try:
                        results[nm] = fut.result(timeout=phase_timeout)
                    except Exception as e:  # noqa: BLE001 — 单阶段失败不拖垮整批
                        results[nm] = OrchestratorReport(
                            phase=nm, status=f"error: {str(e)[:60]}", elapsed_s=0.0,
                        )

        return [
            results.get(nm, OrchestratorReport(
                phase=nm, status="skipped", elapsed_s=0.0,
                details={"reason": "no result"}))
            for nm in names
        ]
