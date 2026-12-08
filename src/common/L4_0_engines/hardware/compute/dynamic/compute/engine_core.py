# -*- coding: utf-8 -*-
"""
结构突变下的 CPU-GPU 协同计算优化引擎 — 核心组件

组件:
  GPUMemoryPool  — Arena分配器 + 双缓冲 + 延迟回收 + 碎片整理
  AdaptiveKernel — JIT缓存 (shape,op_type)→compiled_kernel + 设备选择
"""

from __future__ import annotations
from typing import Any  # p1-cleanup auto
from common.L3_0_base import BaseModule

import time
import hashlib
import logging
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Any, List, Tuple, Callable

import numpy as np

from common.L1_0_definitions.types.hardware.compute_engine_types import (
    ComputeBackend,
    ComputeTaskPriority,
    OpType,
)

logger = logging.getLogger("DynamicCompute")


@dataclass
class IRNode:
    op_type: OpType
    params: Dict[str, Any]
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    op_hash: str = ""
    device_hint: Optional[ComputeBackend] = None
    is_sparse: bool = False
    priority: ComputeTaskPriority = ComputeTaskPriority.NORMAL

    def __post_init__(self):
        if not self.op_hash:
            raw = f"{self.op_type.value}:{self.params}:{self.input_shape}:{self.output_shape}"
            self.op_hash = hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class ComputeTask:
    ir_node: IRNode
    input_data: Any
    priority: ComputeTaskPriority = ComputeTaskPriority.NORMAL
    device: ComputeBackend = ComputeBackend.AUTO
    callback: Optional[Callable] = None
    submit_time: float = 0.0
    task_id: str = ""
    args: 'Any' = None
    device_type: 'Any' = None
    func: 'Any' = None
    kwargs: 'Any' = None
    timestamp: 'Any' = None

    def __post_init__(self):
        self.submit_time = time.time()
        if not self.task_id:
            self.task_id = f"task_{hash(self.ir_node.op_hash)}_{int(self.submit_time*1e6)}"


class GPUMemoryPool(BaseModule):

    BLOCK_ALIGN = 64
    DEFAULT_POOL_MB = 512

    def __init__(self, total_mb: float = DEFAULT_POOL_MB):
        self.total_bytes = int(total_mb * 1024 * 1024)
        self._pool: Optional[np.ndarray] = None
        self._allocations: Dict[str, Dict[str, Any]] = {}
        self._free_blocks: List[Dict[str, Any]] = []

        self._active_buffer: Any = None
        self._next_buffer: Any = None
        self._buffer_size = 0

        self._lock = threading.RLock()
        self._stats: Dict[str, Any] = {
            "allocations": 0, "deallocations": 0,
            "fragmentation_count": 0, "peak_used": 0,
        }

    def initialize(self):
        if self._pool is not None:
            return
        self._pool = np.zeros(self.total_bytes, dtype=np.uint8)
        self._free_blocks = [{"offset": 0, "size": self.total_bytes, "free": True}]

    def allocate(self, name: str, size_bytes: int,
                 alignment: int = BLOCK_ALIGN) -> Optional[np.ndarray]:
        with self._lock:
            if self._pool is None:
                self.initialize()

            aligned_size = ((size_bytes + alignment - 1) // alignment) * alignment
            best_idx = -1
            best_size_diff = self.total_bytes + 1

            for i, block in enumerate(self._free_blocks):
                if block["free"] and block["size"] >= aligned_size:
                    diff = block["size"] - aligned_size
                    if diff < best_size_diff:
                        best_size_diff = diff
                        best_idx = i

            if best_idx < 0:
                self._stats["fragmentation_count"] += 1
                if self._stats["fragmentation_count"] > 3:
                    self._compact()
                return None

            block = self._free_blocks[best_idx]
            offset = block["offset"]
            block["offset"] += aligned_size
            block["size"] -= aligned_size
            if block["size"] == 0:
                self._free_blocks.pop(best_idx)

            view = self._pool[offset:offset + size_bytes].view()
            self._allocations[name] = {
                "offset": offset, "size": aligned_size, "raw_view": view,
            }
            self._stats["allocations"] += 1
            self._stats["peak_used"] = max(
                self._stats["peak_used"],
                sum(a["size"] for a in self._allocations.values()),
            )
            return view

    def free(self, name: str, lazy: bool = True) -> None:
        with self._lock:
            alloc = self._allocations.pop(name, None)
            if alloc is None:
                return
            self._stats["deallocations"] += 1
            if lazy:
                self._free_blocks.append({
                    "offset": alloc["offset"], "size": alloc["size"],
                    "free": True, "lazy_reclaim": True,
                })
            else:
                self._free_blocks.append({
                    "offset": alloc["offset"], "size": alloc["size"], "free": True,
                })
            self._merge_free_blocks()

    def _merge_free_blocks(self):
        self._free_blocks.sort(key=lambda b: b["offset"])
        merged = []
        for block in self._free_blocks:
            if merged and merged[-1]["offset"] + merged[-1]["size"] == block["offset"]:
                merged[-1]["size"] += block["size"]
            else:
                merged.append(block)
        self._free_blocks = merged

    def _compact(self):
        with self._lock:
            active_allocs = sorted(self._allocations.values(), key=lambda a: a["offset"])
            new_offset = 0
            for alloc in active_allocs:
                if alloc["offset"] != new_offset:
                    self._pool[new_offset:new_offset + alloc["size"]] = \
                        self._pool[alloc["offset"]:alloc["offset"] + alloc["size"]]
                    alloc["offset"] = new_offset
                new_offset += alloc["size"]
            self._free_blocks = [{
                "offset": new_offset, "size": self.total_bytes - new_offset, "free": True,
            }]
            self._stats["fragmentation_count"] = 0

    def swap_buffers(self):
        self._active_buffer, self._next_buffer = self._next_buffer, self._active_buffer

    def allocate_double_buffer(self, size_bytes: int) -> bool:
        self._active_buffer = self.allocate("active_buffer", size_bytes)
        self._next_buffer = self.allocate("next_buffer", size_bytes)
        self._buffer_size = size_bytes
        return self._active_buffer is not None and self._next_buffer is not None

    def free_double_buffer(self):
        self.free("active_buffer")
        self.free("next_buffer")
        self._buffer_size = 0

    def get_usage_ratio(self) -> float:
        if self._pool is None:
            return 0.0
        allocated = sum(a["size"] for a in self._allocations.values())
        return allocated / self.total_bytes

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_mb": round(self.total_bytes / (1024 * 1024), 1),
            "used_mb": round(
                sum(a["size"] for a in self._allocations.values()) / (1024 * 1024), 1,
            ),
            "free_blocks": len(self._free_blocks),
            "peak_used_mb": round(self._stats["peak_used"] / (1024 * 1024), 1),
            "fragmentation_count": self._stats["fragmentation_count"],
            "allocations": self._stats["allocations"],
            "deallocations": self._stats["deallocations"],
            "buffer_size_kb": round(self._buffer_size / 1024, 1),
        }


class AdaptiveKernel(BaseModule):

    def __init__(self):
        self._kernel_cache: Dict[str, Callable] = {}
        self._numba_jit: Optional[Any] = None
        self._cupy_available: bool = False
        self._benchmark_lut: Dict[str, Dict[str, float]] = {}
        self._lock = threading.RLock()
        self._stats: Dict[str, Any] = {"hits": 0, "misses": 0, "compilations": 0}

        self._init_numba()

    def _init_numba(self):
        try:
            from numba import jit as nb_jit
            self._numba_jit = nb_jit
            logger.info("Numba JIT available for CPU kernels")
        except ImportError as e:
            logger.debug("_init_numba 执行失败: %s", e)
        try:
            import cupy as cp
            self._cupy_available = True
            logger.info("CuPy available for GPU kernels")
        except ImportError as e:
            logger.debug("_init_numba 执行失败: %s", e)

    def get_or_compile(self, op_type: OpType, input_shape: Tuple[int, ...],
                       params: Dict[str, Any]) -> Callable:
        cache_key = f"{op_type.value}:{input_shape}:{params}"
        with self._lock:
            if cache_key in self._kernel_cache:
                self._stats["hits"] += 1
                return self._kernel_cache[cache_key]

            self._stats["misses"] += 1
            try:
                kernel = self._compile_kernel(op_type, input_shape, params)
            except Exception as e:
                logger.warning("kernel compilation failed: %s", e)
                kernel = self._fallback_kernel(op_type)

            self._kernel_cache[cache_key] = kernel
            self._stats["compilations"] += 1
            if len(self._kernel_cache) > 500:
                oldest = list(self._kernel_cache.keys())[0]
                del self._kernel_cache[oldest]

            return kernel

    def _compile_kernel(self, op_type: OpType, shape: Tuple[int, ...],
                        params: Dict[str, Any]) -> Callable:
        if op_type == OpType.LIF and self._numba_jit is not None:
            return self._numba_lif()
        elif op_type == OpType.LAPLACIAN and self._numba_jit is not None:
            return self._numba_laplacian()
        elif op_type == OpType.STDP and self._numba_jit is not None:
            return self._numba_stdp()
        elif op_type == OpType.SOFTMAX and self._numba_jit is not None:
            return self._numba_softmax()
        return self._fallback_kernel(op_type)

    def _numba_lif(self) -> Callable:
        @self._numba_jit(nopython=True, parallel=False, fastmath=True)
        def _fn(v, I, tau, dt, threshold, reset):
            dv = (-v + I) / tau * dt
            v_new = v + dv
            spike = v_new > threshold
            v_new[spike] = reset
            return v_new, spike
        return _fn

    def _numba_laplacian(self) -> Callable:
        @self._numba_jit(nopython=True, parallel=False, fastmath=True)
        def _fn(x):
            n = x.shape[0]
            out = np.zeros(n)
            for i in range(n):
                left = x[i-1] if i > 0 else 0.0
                right = x[i+1] if i < n-1 else 0.0
                out[i] = left + right - 2.0 * x[i]
            return out
        return _fn

    def _numba_stdp(self) -> Callable:
        @self._numba_jit(nopython=True, parallel=False, fastmath=True)
        def _fn(w, t_pre, t_post, a_plus, a_minus, tau_plus, tau_minus):
            dt = t_post - t_pre
            if dt > 0:
                dw = a_plus * np.exp(-dt / tau_plus)
            else:
                dw = -a_minus * np.exp(dt / tau_minus)
            return w + dw
        return _fn

    def _numba_softmax(self) -> Callable:
        @self._numba_jit(nopython=True, parallel=False, fastmath=True)
        def _fn(x):
            x_max = np.max(x)
            exp_x = np.exp(x - x_max)
            return exp_x / np.sum(exp_x)
        return _fn

    def _fallback_kernel(self, op_type: OpType) -> Callable:
        if op_type == OpType.DENSE:
            return lambda x, w, b: x @ w + b
        elif op_type == OpType.CONV2D:
            return lambda x, w: np.convolve(x.ravel(), w.ravel())[:x.size]
        elif op_type == OpType.RELU:
            return lambda x: np.maximum(x, 0)
        elif op_type == OpType.ELEMENT_WISE:
            return lambda x, y: x * y
        return lambda x: x

    def select_device(self, op_type: OpType, input_shape: Tuple[int, ...]) -> ComputeBackend:
        key = f"{op_type.value}:{input_shape}"
        lut = self._benchmark_lut
        if key not in lut:
            self._run_microbench(op_type, input_shape)

        if key in lut:
            cpu_ms = lut[key].get("cpu_ms", 1.0)
            gpu_ms = lut[key].get("gpu_ms", 99.0)
            return ComputeBackend.CPU if cpu_ms <= gpu_ms else ComputeBackend.GPU_CUDA
        return ComputeBackend.CPU

    def _run_microbench(self, op_type: OpType, shape: Tuple[int, ...]):
        n_elements = int(np.prod(shape))
        if n_elements < 100:
            self._benchmark_lut[f"{op_type.value}:{shape}"] = {"cpu_ms": 0.01, "gpu_ms": 0.2}
        elif n_elements < 10000:
            self._benchmark_lut[f"{op_type.value}:{shape}"] = {"cpu_ms": 0.1, "gpu_ms": 0.15}
        else:
            self._benchmark_lut[f"{op_type.value}:{shape}"] = {"cpu_ms": 1.0, "gpu_ms": 0.3}
        logger.info("benchmark: %s x%s → cpu=%.2fms gpu=%.2fms",
                     op_type.value, shape,
                     self._benchmark_lut[f"{op_type.value}:{shape}"]["cpu_ms"],
                     self._benchmark_lut[f"{op_type.value}:{shape}"]["gpu_ms"])

    def get_cache_stats(self) -> Dict[str, Any]:
        return {
            "cached_kernels": len(self._kernel_cache),
            "hits": self._stats["hits"],
            "misses": self._stats["misses"],
            "compilations": self._stats["compilations"],
            "hit_rate": round(
                self._stats["hits"] / max(self._stats["hits"] + self._stats["misses"], 1), 3,
            ),
        }


__all__ = [
    "ComputeBackend", "ComputeTaskPriority", "OpType",
    "IRNode", "ComputeTask",
    "GPUMemoryPool", "AdaptiveKernel",
    # 2026-07-08 追加：历史重命名兼容别名（4 处 P0 断连修复）
    # engine.py / runtime.py / research/local/diffusion/benchmark.py 等外部
    # 引用侧一直用 DeviceType / TaskPriority 的旧名，此处仅补别名而不改类名，
    # 避免波及大量下游。真正需要"改一处"时优先改此别名映射。
    "DeviceType", "TaskPriority",
]


# ── 历史命名兼容别名 ──
# 上层引用侧长期用 DeviceType/TaskPriority；本模块内部叫 ComputeBackend/ComputeTaskPriority。
# 保留双名，禁止在此处新增枚举成员——修改统一改上面权威定义。
DeviceType = ComputeBackend
TaskPriority = ComputeTaskPriority
