# -*- coding: utf-8 -*-
"""
多计算单元统一编排器（Phase 6.7 P1）

核心命题: 多摄像头/多计算单元/多 GPU 的并行=串行调用是同一类问题——
统一入口 `submit()`, 并行/串行只是调度策略参数, 不是两套代码。

组件:
  MultiComputeOrchestrator — 统一计算调度入口（包装 HeterogeneousScheduler + 多GPU）
    - submit(fn, device)    并行(线程池)/串行(排队) 同入口
    - _detect()             探测计算单元：CPU 核数 + GPU 后端（xpu→cuda 自适应）
    - get_activation_report() 每计算单元状态（L13）

设计原则:
  - L16 不新建框架: 复用 HeterogeneousScheduler(CPU/GPU队列+优先级) + GPUMemoryPool
  - 不改造 Phase 6 已验证的 UnifiedPipelineEngine 核心 → 通过 engine.set_hook 注入
  - L8 优雅降级: 任一计算单元不可用 → log + skip, 不 crash
  - 多GPU: 任务可显式指定 cuda:N, 用 torch.cuda.device(gpu_id) 上下文

用法:
  orch = MultiComputeOrchestrator()
  orch.submit(fn, device="cuda:0", parallel=True)
  orch.submit(fn, device="cpu", parallel=False)
  report = orch.get_activation_report()
"""
from __future__ import annotations

import logging
import time
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple
_logger = logging.getLogger(__name__)

_l = logging.getLogger("MultiComputeOrchestrator")


class MultiComputeOrchestrator:
    """多计算单元统一编排器（并行/串行同入口）"""

    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
        self._gpu_count: int = 0
        self._gpu_names: List[str] = []
        self._gpu_backend: Optional[str] = None  # "xpu" / "cuda" / None
        self._cpu_cores: int = 1
        self._activation: Dict[str, Dict[str, Any]] = {}
        self._stats: Dict[str, Any] = {
            "submitted": 0, "executed": 0, "failed": 0,
            "parallel": 0, "serial": 0,
        }
        self._lock = threading.RLock()
        self._executor: Any = None
        self._detect()

    # ── 能力探测（L13 激活报告基础） ──

    def _detect(self) -> None:
        """探测可用计算单元（CPU 核数 + GPU 数量/名称）"""
        try:
            import multiprocessing
            self._cpu_cores = multiprocessing.cpu_count()
            self._activation["cpu"] = {
                "ok": True, "error": None, "cores": self._cpu_cores, "active": True,
            }
        except Exception as e:
            self._activation["cpu"] = {"ok": False, "error": f"{type(e).__name__}: {e}", "active": False}

        # GPU 计算单元：xpu（Intel Arc，项目主力）优先 → cuda 降级；两者皆无 → inactive。
        # [修复 2026-09-10] 原实现只探测 cuda → Intel Arc 机器上 gpu 单元永远 inactive，
        # 异构编排无法用上 Arc。改为 xpu→cuda 统一后端抽象（复用 torch 原生后端）。
        try:
            import torch
            xpu_ok = hasattr(torch, "xpu") and torch.xpu.is_available()
            cuda_ok = torch.cuda.is_available()
            if xpu_ok:
                self._gpu_backend = "xpu"
                self._gpu_count = torch.xpu.device_count()
                self._gpu_names = [torch.xpu.get_device_name(i)
                                   for i in range(self._gpu_count)]
            elif cuda_ok:
                self._gpu_backend = "cuda"
                self._gpu_count = torch.cuda.device_count()
                self._gpu_names = [torch.cuda.get_device_name(i)
                                   for i in range(self._gpu_count)]
            else:
                self._gpu_backend = None
                self._gpu_count = 0
                self._gpu_names = []
            self._activation["gpu"] = {
                "ok": True, "error": None,
                "active": self._gpu_backend is not None,
                "backend": self._gpu_backend,
                "count": self._gpu_count, "devices": self._gpu_names,
                **({} if self._gpu_backend else {"note": "xpu/cuda 均不可用"}),
            }
        except Exception as e:
            self._gpu_backend = None
            self._gpu_count = 0
            self._activation["gpu"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}", "active": False,
                "backend": None, "count": 0, "devices": [],
            }

        # 异构调度器（CPU/GPU 队列）探测
        try:
            from common.L4_0_engines.hardware.compute.dynamic.compute.engine.runtime import HeterogeneousScheduler
            from common.L4_0_engines.hardware.compute.dynamic.compute.engine_core import AdaptiveKernel
            self._kernel = AdaptiveKernel()
            self._hetero_scheduler = HeterogeneousScheduler(kernel_cache=self._kernel)
            self._activation["heterogeneous_scheduler"] = {
                "ok": True, "error": None, "active": True,
            }
        except Exception as e:
            self._hetero_scheduler = None
            self._kernel = None
            self._activation["heterogeneous_scheduler"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}", "active": False,
            }

    # ── 统一调度入口（并行=串行同一入口） ──

    def submit(self, fn: Callable, device: str = "auto",
               parallel: bool = True, *args, **kwargs) -> Any:
        """统一任务提交入口

        Args:
            fn: 可调用对象
            device: "auto" | "cpu" | "cuda" | "cuda:0" | "cuda:1" ...
            parallel: True → 线程池并发; False → 同入口排队串行
            *args/**kwargs: 透传给 fn

        Returns:
            执行结果（串行/并行均返回 fn 的返回值）
        """
        self._stats["submitted"] += 1
        if parallel:
            self._stats["parallel"] += 1
        else:
            self._stats["serial"] += 1

        # 显式 GPU 指定: torch.xpu.device / torch.cuda.device 上下文（后端自适应）
        def _run() -> Any:
            try:
                ctx = self._device_context(device)
                if ctx is not None:
                    with ctx:
                        result = fn(*args, **kwargs)
                else:
                    result = fn(*args, **kwargs)
                self._stats["executed"] += 1
                return result
            except Exception as e:
                self._stats["failed"] += 1
                _l.warning("计算任务失败 (device=%s): %s", device, e)
                return None

        if not parallel:
            # 串行 = 同入口排队执行
            with self._lock:
                return _run()

        # 并行 = 线程池并发
        if self._executor is None:
            from concurrent.futures import ThreadPoolExecutor
            self._executor = ThreadPoolExecutor(max_workers=self.max_workers)
        return self._executor.submit(_run)

    def _device_context(self, device: str) -> Any:
        """按 device 字符串返回 GPU 设备上下文（xpu/cuda 自适应）；非 GPU/不可用 → None。

        device: "auto"(None) / "cpu"(None) / "xpu:0" / "cuda:0" ...
        只有与探测到的后端一致且设备数>0 才返回上下文；否则 None（在当前设备执行，L8）。
        """
        if not device or device == "auto":
            return None
        backend = str(device).split(":")[0]
        if backend not in ("xpu", "cuda"):
            return None
        if self._gpu_backend != backend or self._gpu_count <= 0:
            return None
        try:
            gpu_id = int(str(device).split(":")[1])
        except (IndexError, ValueError) as e:
            _logger.warning("_device_context 执行失败: %s", e)
            gpu_id = 0
        gpu_id = min(gpu_id, self._gpu_count - 1)
        try:
            import torch
            mod = torch.xpu if backend == "xpu" else torch.cuda
            return mod.device(gpu_id)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_device_context 执行失败: %s", e)
            return None

    # ── 钩子注入（不改引擎核心） ──

    def register_parallel_hook(self, engine: Any, stage_names: Optional[List[str]] = None) -> Dict[str, str]:
        """向 UnifiedPipelineEngine 注入并行调度钩子（stage_handler:{stage}）

        钩子优先于引擎默认 ThreadPoolExecutor —— 通过引擎既有 set_hook 机制接入,
        不修改 unified_pipeline_engine.py 核心逻辑。

        Args:
            engine: UnifiedPipelineEngine 实例
            stage_names: 要接管并行调度的阶段名（默认 common 并行阶段）

        Returns:
            {stage_name: "registered"|"skipped"}
        """
        default_stages = ["encoding", "fusion", "matrix_core", "association"]
        stages = stage_names or default_stages
        result: Dict[str, str] = {}
        for stage in stages:
            try:
                def _make_handler(stage_name: str) -> Callable:
                    def _handler(instances: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
                        out: Dict[str, Any] = {"parallel_executed": True, "scheduler": "multi_compute"}
                        futures = {}
                        for name, inst in instances.items():
                            if inst is None:
                                continue
                            if hasattr(inst, "forward"):
                                future = self.submit(inst.forward, device="auto", parallel=True)
                                futures[name] = future
                        for name, fut in futures.items():
                            try:
                                out[name] = {"ok": True, "shape": _safe_shape(fut.result())}
                            except Exception as e:
                                _logger.warning("_handler 执行失败: %s", e)
                                out[name] = {"ok": False}
                        return out
                    return _handler

                engine.set_hook(f"stage_handler:{stage}", _make_handler(stage))
                result[stage] = "registered"
            except Exception as e:
                result[stage] = f"skipped: {type(e).__name__}"
        return result

    def get_activation_report(self) -> Dict[str, Any]:
        """输出各计算单元激活状态（L13）"""
        ok_count = sum(1 for a in self._activation.values() if a.get("ok"))
        return {
            "module": "MultiComputeOrchestrator (Phase 6.7 P1)",
            "active_units": ok_count,
            "total_units": len(self._activation),
            "degraded": ok_count < len(self._activation),
            "units": self._activation,
            "stats": dict(self._stats),
        }

    def shutdown(self) -> None:
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False)
            except Exception as e:
                _logger.warning("shutdown 执行失败: %s", e)
            self._executor = None


def _safe_shape(x: Any) -> str:
    try:
        if hasattr(x, "shape"):
            return str(tuple(x.shape))
    except Exception as e:
        _logger.warning("_safe_shape 执行失败: %s", e)
    return ""


__all__ = ["MultiComputeOrchestrator"]
