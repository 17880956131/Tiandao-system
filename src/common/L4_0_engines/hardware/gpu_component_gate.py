# -*- coding: utf-8 -*-
"""
GPU 组件门控包装器（P502）——真正让 GPU 组件搬显存前经过调度器排队。

组件要搬到 GPU（xpu/cuda）前，先向 GpuCohortScheduler 申请配额：
  - 组件池内 + 组队未满 → 获得配额，执行 .to(device) 驻留。
  - 超限 → 排队等待（acquire_and_wait 阻塞），等释放唤醒再搬；
    排队超时仍无配额 → 降级 CPU（不阻塞装配，优雅降级）。

- 非 GPU 设备（cpu）→ 透传不阻塞（CPU 降级模式安全）。
- 调度器未启用 → 直接 .to(device)（无门控，保持原行为）。

用法：
    from common.L4_0_engines.hardware.gpu_component_gate import (
        move_module_to_gpu, release_gpu, GpuComponentGate)
    model = move_module_to_gpu(model, "llm_3b", "xpu")   # 排队拿配额后搬
    release_gpu("llm_3b")                                # 释放回馈池
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger("gpu_component_gate")


def estimate_module_mb(module) -> int:
    """估算模块显存需求（4 字节/元素，含参数 + 缓冲区）。"""
    total = 0
    params = getattr(module, "parameters", None)
    if params is not None:
        try:
            for p in params():
                if hasattr(p, "numel"):
                    total += int(p.numel()) * 4
        except Exception as e:  # noqa: BLE001 — 单参数估算失败不影响整体
            logger.warning("estimate_module_mb 执行失败: %s", e)
    buffers = getattr(module, "buffers", None)
    if buffers is not None:
        try:
            for b in buffers():
                if hasattr(b, "numel"):
                    total += int(b.numel()) * 4
        except Exception as e:  # noqa: BLE001
            logger.warning("estimate_module_mb 执行失败: %s", e)
    return max(1, total // (1024 * 1024))


def _is_gpu_device(device) -> bool:
    try:
        dev = str(device).lower()
    except Exception as e:  # noqa: BLE001
        logger.warning("_is_gpu_device 执行失败: %s", e)
        return False
    return "xpu" in dev or "cuda" in dev


class GpuComponentGate:
    """GPU 组件门控：搬显存前经过调度器 acquire_and_wait 排队。"""

    def __init__(self, scheduler=None):
        if scheduler is None:
            from common.L4_0_engines.hardware.gpu_cohort_scheduler import (
                get_gpu_cohort_scheduler,
            )
            scheduler = get_gpu_cohort_scheduler()
        self._scheduler = scheduler

    def enabled(self) -> bool:
        return self._scheduler is not None

    def move_in(self, module, name: str, device, priority: int = 0,
                timeout: Optional[float] = 300.0):
        """把模块搬到目标设备；GPU 设备先经调度器排队门控。返回迁移后模块。

        排队超时无配额 → 返回原模块（降级 CPU），不抛异常不阻塞装配。
        """
        if not _is_gpu_device(device):
            # CPU / 非 GPU 透传（CPU 降级模式安全，不排队）
            try:
                return module.to(device)
            except Exception as e:  # noqa: BLE001
                logger.warning("move_in 执行失败: %s", e)
                return module
        if self._scheduler is None:
            # 调度器未启用 → 无门控，直接搬（保持原行为）
            return module.to(device)
        size_mb = estimate_module_mb(module)
        ok = self._scheduler.acquire_and_wait(name, size_mb, priority, timeout)
        if not ok:
            logger.warning(
                "[GPU-Gate] %s 未获GPU配额(排队超时), 降级CPU size=%dMB", name, size_mb)
            return module
        logger.info("[GPU-Gate] %s 获GPU配额(%dMB), 搬至%s", name, size_mb, device)
        return module.to(device)

    def move_out(self, name: str) -> None:
        if self._scheduler is not None:
            self._scheduler.release(name)
            logger.info("[GPU-Gate] %s 释放GPU配额(回馈池)", name)

    def report(self):
        return self._scheduler.get_report() if self._scheduler is not None else None


def move_module_to_gpu(module, name: str, device, priority: int = 0,
                       timeout: Optional[float] = 300.0):
    """便捷入口：模块搬到 GPU 前经调度器排队门控。"""
    return GpuComponentGate().move_in(module, name, device, priority, timeout)


def release_gpu(name: str) -> None:
    """便捷入口：释放 GPU 配额回馈池。"""
    GpuComponentGate().move_out(name)


def _pool_key(device) -> str:
    """把设备（真实字符串或池名）映射到算力调度器设备池名。"""
    d = str(device).lower()
    if "xpu" in d or "cuda" in d or d == "gpu":
        return "gpu"
    if d in ("cpu", "npu"):
        return d
    return d


def move_compute(module, name: str, device: str = "gpu", priority: int = 0,
                 timeout: Optional[float] = 300.0):
    """算力组件门控（P502 泛化）：任何算力组件（GPU/CPU/NPU）执行/搬移前，
    经算力调度器对应设备池排队。

    - device 传真实设备字符串（'xpu'/'cuda'/'cpu'/'npu'），自动映射到设备池。
    - 对应设备池不存在 → 直接透传（无门控，保持原行为）。
    - 排队超时无配额 → 返回原模块（降级，不阻塞装配）。
    - GPU → 配额获得后 .to(device) 搬移；CPU/NPU → 配额获得后透传
      （.to('cpu') 为 no-op，额度用于控制并发执行数）。
    """
    try:
        from common.L4_0_engines.hardware.gpu_cohort_scheduler import (
            get_compute_scheduler,
        )
        cs = get_compute_scheduler()
    except Exception as e:  # noqa: BLE001 — 调度器不可用直接搬
        logger.warning("move_compute 执行失败: %s", e)
        cs = None
    pool_key = _pool_key(device)
    pool = cs.pools().get(pool_key) if (cs is not None and hasattr(cs, "pools")) else None
    if pool is None:
        # 无该设备池 → 直接搬（保持原行为）
        try:
            return module.to(device)
        except Exception as e:  # noqa: BLE001
            logger.warning("move_compute 执行失败: %s", e)
            return module
    size_mb = estimate_module_mb(module)
    ok = pool.acquire_and_wait(name, size_mb, priority, timeout)
    if not ok:
        logger.warning(
            "[Compute-Gate] %s 未获%s池配额(排队超时), 降级CPU size=%dMB",
            name, pool_key, size_mb)
        return module
    logger.info("[Compute-Gate] %s 获%s池配额(%dMB)", name, pool_key, size_mb)
    try:
        return module.to(device)
    except Exception as e:  # noqa: BLE001 — 非GPU设备 .to() no-op 或失败均无害
        logger.warning("move_compute 执行失败: %s", e)
        return module


def release_compute(name: str, device: str = "gpu") -> None:
    """释放算力配额回馈对应设备池（P502 泛化）。"""
    try:
        from common.L4_0_engines.hardware.gpu_cohort_scheduler import (
            get_compute_scheduler,
        )
        cs = get_compute_scheduler()
        pool_key = _pool_key(device)
        pool = cs.pools().get(pool_key) if (cs is not None and hasattr(cs, "pools")) else None
        if pool is not None:
            pool.release(name)
            logger.info("[Compute-Gate] %s 释放%s池配额(回馈池)", name, pool_key)
    except Exception as e:  # noqa: BLE001 — 释放失败无害
        logger.warning("release_compute 执行失败: %s", e)
