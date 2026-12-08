# -*- coding: utf-8 -*-
"""
ParallelInitSorter — 智能并行初始化排序器

设计目标：
1. 异步并行初始化 — 相互独立的模块同时初始化
2. 同步并行初始化 — 需要在同一时间点完成，强制Barrier等待
3. 同步等待初始化 — 严格依赖链，必须按顺序执行

架构设计：
- 批次化并行：按依赖深度分批次，每批次内并行初始化
- 线程池执行：使用 ThreadPoolExecutor 并行初始化
- Barrier同步：批次间使用Barrier确保所有模块都完成后再进入下一批次
- 优先级调度：高优先级模块优先初始化
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ._types import (
    InitBatch,
    InitMode,
    InitReportTypes as InitReport,
    InitStep
) # [修复 2026-08-17 代码内部死引用专项] _types 中真实类名为 InitReportTypes

logger = logging.getLogger("ParallelInit")


class ParallelInitSorter(BaseModule):
    """智能并行初始化排序器

    使用方法：
        sorter = ParallelInitSorter(steps=steps)
        batches = sorter.compute_batches()
        report = sorter.execute_batches(batches, executor)
    """

    def __init__(
        self,
        steps: List[Dict[str, Any]],
        pre_existing: Optional[Set[str]] = None,
        max_workers: int = 8,
    ):
        """初始化排序器

        Args:
            steps: 原始初始化步骤列表（来自YAML配置）
            pre_existing: 预先存在的属性集合（不需要初始化）
            max_workers: 最大并行工作线程数
        """
        self._raw_steps = steps
        self._pre_existing = pre_existing or set()
        self._max_workers = max_workers

        # 构建依赖图
        self._deps: Dict[str, Set[str]] = {}
        self._step_map: Dict[str, InitStep] = {}
        self._stage_map: Dict[str, str] = {}
        self._all_attrs: Set[str] = set()

        self._parse_steps()
        self._compute_mode()

    def _parse_steps(self):
        """解析原始步骤，构建依赖图"""
        for step in self._raw_steps:
            method = step.get("method", "")
            if not method:
                continue

            # 获取所有属性名
            attr = step.get("attr") or step.get("target", "")
            sub = step.get("sub", {})
            attrs = []
            if attr:
                attrs.append(attr)
            attrs.extend(sub.values())

            stage = step.get("_stage", step.get("stage", ""))

            # 处理依赖
            explicit_deps = set(step.get("depends_on", []))
            # 过滤掉已存在的依赖
            filtered_deps = {d for d in explicit_deps if d not in self._pre_existing}

            for a in attrs:
                self._all_attrs.add(a)
                # 设置依赖关系（即使为空也要设置）
                self._deps[a] = filtered_deps
                self._stage_map[a] = stage
                self._step_map[a] = InitStep(
                    method=method,
                    attr=a,
                    stage=stage,
                    deps=filtered_deps,
                    priority=step.get("priority", 50),
                    timeout=step.get("timeout", 30.0),
                    retry=step.get("retry", 3),
                )

    def _compute_mode(self):
        """计算每个步骤的初始化模式"""
        depth = self._compute_depth()

        for attr, d in depth.items():
            step = self._step_map.get(attr)
            if step:
                if d == 0:
                    step.mode = InitMode.ASYNC_PARALLEL
                elif d == 1:
                    step.mode = InitMode.ASYNC_PARALLEL
                else:
                    step.mode = InitMode.SYNC_PARALLEL

    def _compute_depth(self) -> Dict[str, int]:
        """计算每个属性的依赖深度"""
        depth: Dict[str, int] = {}
        visited: Set[str] = set()

        def _get_depth(attr: str) -> int:
            if attr in depth:
                return depth[attr]

            if attr in visited:
                return 0  # 循环依赖，保守处理

            visited.add(attr)
            deps = self._deps.get(attr, set())

            if not deps:
                depth[attr] = 0
                return 0

            max_dep_depth = 0
            for dep in deps:
                if dep in self._pre_existing:
                    continue
                dep_depth = _get_depth(dep)
                max_dep_depth = max(max_dep_depth, dep_depth)

            depth[attr] = max_dep_depth + 1
            return max_dep_depth + 1

        for attr in self._all_attrs:
            if attr not in depth:  # 避免重复计算
                _get_depth(attr)

        return depth

    def compute_batches(self) -> List[InitBatch]:
        """计算初始化批次

        Returns:
            List[InitBatch]: 批次列表，每批次可并行执行
        """
        batches: List[InitBatch] = []
        batch_id = 1

        # 按深度分层
        depth = self._compute_depth()
        depth_groups: Dict[int, List[str]] = {}
        for attr, d in depth.items():
            if d not in depth_groups:
                depth_groups[d] = []
            depth_groups[d].append(attr)

        # 对每层内部按优先级排序
        for d in sorted(depth_groups.keys()):
            attrs = sorted(
                depth_groups[d],
                key=lambda a: self._step_map[a].priority,
                reverse=True
            )

            # 该深度的所有模块可以并行
            steps = [self._step_map[a] for a in attrs if a in self._step_map]

            if steps:
                # 如果只有一个步骤且没有依赖，可以合并到下一个批次
                if len(steps) == 1 and steps[0].deps:
                    mode = InitMode.SEQUENTIAL
                elif len(steps) > 1:
                    mode = InitMode.ASYNC_PARALLEL
                else:
                    # 单个步骤且无依赖，尝试合并
                    mode = InitMode.SEQUENTIAL

                batch = InitBatch(
                    batch_id=batch_id,
                    steps=steps,
                    mode=mode,
                    barrier=threading.Barrier(len(steps)) if mode == InitMode.SYNC_PARALLEL else None,
                )
                batches.append(batch)
                batch_id += 1

        return batches

    def execute_batches(
        self,
        batches: List[InitBatch],
        init_callback: Callable[[InitStep], Any],
        target: Any,
        logger_obj: Optional[logging.Logger] = None,
    ) -> InitReport:
        """执行所有批次

        Args:
            batches: 批次列表
            init_callback: 初始化回调函数
            target: 初始化目标对象（通常是 TiandaoSystem）
            logger_obj: 日志对象

        Returns:
            InitReport: 初始化报告
        """
        log = logger_obj or logger
        report = InitReport()
        report.total_steps = sum(len(b) for b in batches)
        report.total_batches = len(batches)

        t0 = time.time()

        for batch in batches:
            bt0 = time.time()
            log.info(
                "[ParallelInit] 批次 %d/%d 开始: %d个模块, 模式=%s",
                batch.batch_id, len(batches), len(batch), batch.mode.value
            )

            if batch.mode == InitMode.ASYNC_PARALLEL:
                self._execute_parallel_batch(batch, init_callback, target, log)
            elif batch.mode == InitMode.SYNC_PARALLEL:
                self._execute_sync_batch(batch, init_callback, target, log)
            else:
                self._execute_sequential_batch(batch, init_callback, target, log)

            bt_ms = (time.time() - bt0) * 1000
            report.batch_times_ms.append(bt_ms)
            report.errors.extend(batch.errors)

            log.info(
                "[ParallelInit] 批次 %d 完成: %d个模块, 耗时=%.0fms, 错误=%d",
                batch.batch_id, len(batch), bt_ms, len(batch.errors)
            )

        report.total_time_ms = (time.time() - t0) * 1000
        report.parallel_steps = sum(1 for b in batches if len(b) > 1)
        report.sequential_steps = sum(1 for b in batches if len(b) == 1)

        log.info(
            "[ParallelInit] 全部完成: %s",
            report.summary()
        )

        return report

    def _execute_parallel_batch(
        self,
        batch: InitBatch,
        init_callback: Callable[[InitStep], Any],
        target: Any,
        log: logging.Logger,
    ):
        """执行并行批次（异步并行）"""
        futures: Dict[str, Future] = {}

        with ThreadPoolExecutor(max_workers=min(len(batch), self._max_workers)) as executor:
            for step in batch.steps:
                future = executor.submit(self._init_step, step, init_callback, target, log)
                futures[step.attr] = future

            # 等待所有完成
            for attr, future in futures.items():
                try:
                    result = future.result(timeout=30.0)
                    if result is not None:
                        setattr(target, attr, result)
                    batch.completed += 1
                except Exception as e:
                    log.warning("[ParallelInit] %s 初始化失败: %s", attr, str(e)[:60])
                    batch.errors.append((attr, str(e)))

    def _execute_sync_batch(
        self,
        batch: InitBatch,
        init_callback: Callable[[InitStep], Any],
        target: Any,
        log: logging.Logger,
    ):
        """执行同步批次（所有模块必须同时完成）"""
        results: Dict[str, Any] = {}
        lock = threading.Lock()
        errors: Dict[str, str] = {}

        def worker(step: InitStep):
            try:
                result = self._init_step(step, init_callback, target, log)
                with lock:
                    results[step.attr] = result
                    batch.completed += 1
                    # 等待所有同伴
                    if batch.barrier:
                        batch.barrier.wait(timeout=step.timeout)
            except Exception as e:
                with lock:
                    errors[step.attr] = str(e)
                    batch.errors.append((step.attr, str(e)))
                    if batch.barrier:
                        try:
                            batch.barrier.wait(timeout=0.1)
                        except threading.BrokenBarrierError as e:
                            logger.warning("worker 执行失败: %s", e)

        threads = []
        for step in batch.steps:
            t = threading.Thread(target=worker, args=(step,), name=f"init-{step.attr}")
            t.start()
            threads.append(t)

        # 等待所有线程
        for t in threads:
            t.join(timeout=60.0)

        # 设置属性
        for attr, result in results.items():
            setattr(target, attr, result)

    def _execute_sequential_batch(
        self,
        batch: InitBatch,
        init_callback: Callable[[InitStep], Any],
        target: Any,
        log: logging.Logger,
    ):
        """执行顺序批次（严格依赖链）"""
        for step in batch.steps:
            try:
                result = self._init_step(step, init_callback, target, log)
                if result is not None:
                    setattr(target, step.attr, result)
                batch.completed += 1
            except Exception as e:
                log.warning("[ParallelInit] %s 初始化失败: %s", step.attr, str(e)[:60])
                batch.errors.append((step.attr, str(e)))

    def _init_step(
        self,
        step: InitStep,
        init_callback: Callable[[InitStep], Any],
        target: Any,
        log: logging.Logger,
    ) -> Any:
        """执行单个初始化步骤"""
        log.debug("[ParallelInit] 初始化 %s (mode=%s)", step.attr, step.mode.value)

        try:
            result = init_callback(step)
            return result
        except Exception as e:
            log.warning("[ParallelInit] %s 失败: %s", step.attr, str(e)[:80])
            raise

    def get_batch_summary(self, batches: List[InitBatch]) -> str:
        """获取批次摘要"""
        lines = []
        for batch in batches:
            attrs = [s.attr for s in batch.steps]
            lines.append(
                f"批次{batch.batch_id} [{batch.mode.value}]: {attrs[:5]}"
                + ("..." if len(attrs) > 5 else "")
            )
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# 便捷函数
# ═══════════════════════════════════════════════════════════════════════════════


def parallel_sort_steps(
    steps: List[Dict[str, Any]],
    pre_existing: Optional[Set[str]] = None,
    max_workers: int = 8,
) -> List[InitBatch]:
    """便捷函数：并行排序步骤

    Args:
        steps: 原始初始化步骤
        pre_existing: 预先存在的属性
        max_workers: 最大并行数

    Returns:
        排序后的批次列表
    """
    sorter = ParallelInitSorter(steps, pre_existing, max_workers)
    return sorter.compute_batches()


def execute_parallel_init(
    batches: List[InitBatch],
    init_callback: Callable[[InitStep], Any],
    target: Any,
    logger_obj: Optional[logging.Logger] = None,
) -> InitReport:
    """便捷函数：执行并行初始化

    Args:
        batches: 批次列表
        init_callback: 初始化回调
        target: 目标对象
        logger_obj: 日志对象

    Returns:
        初始化报告
    """
    sorter = ParallelInitSorter([])
    return sorter.execute_batches(batches, init_callback, target, logger_obj)


__all__ = [
    "ParallelInitSorter",
    "InitStep",
    "InitBatch",
    "InitReport",
    "InitMode",
    "parallel_sort_steps",
    "execute_parallel_init",
]
