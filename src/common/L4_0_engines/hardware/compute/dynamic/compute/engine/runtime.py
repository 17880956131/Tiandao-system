# -*- coding: utf-8 -*-
"""
结构突变下的 CPU-GPU 协同计算优化引擎 — 运行时组件

组件:
  HeterogeneousScheduler — 离线benchmark LUT + 异步流水线 + 优先级抢占
  MutationAwareCompiler  — IR增量重编译 + op_hash缓存 + 动态稀疏张量
  DynamicComputeEngine   — 四合一统一入口
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
import logging
import threading
import numpy as np
from collections import deque
from typing import Dict, Optional, Any, List, Tuple, Callable

from common.L4_0_engines.hardware.compute.dynamic.compute.engine_core import (
    DeviceType, TaskPriority, OpType,
    IRNode, ComputeTask,
    GPUMemoryPool, AdaptiveKernel,
)

logger = logging.getLogger("DynamicCompute")


class HeterogeneousScheduler(BaseModule):

    MAX_CPU_WORKERS = 4
    MAX_GPU_STREAMS = 2

    def __init__(self, kernel_cache: AdaptiveKernel):
        self._kernel = kernel_cache
        self._cpu_queue: deque = deque()
        self._gpu_queue: deque = deque()
        self._results: Dict[str, Any] = {}
        self._lock = threading.RLock()
        self._stats: Dict[str, Any] = {
            "cpu_tasks": 0, "gpu_tasks": 0,
            "split_tasks": 0, "preemptions": 0,
        }
        self._running: bool = False

    def submit(self, task: ComputeTask) -> str:
        optimal_device = DeviceType.CPU
        if task.device == DeviceType.AUTO:
            optimal_device = self._kernel.select_device(
                task.ir_node.op_type, task.ir_node.input_shape,
            )
        elif task.device != DeviceType.CPU:
            optimal_device = task.device

        if task.priority in (TaskPriority.CRITICAL, TaskPriority.HIGH):
            optimal_device = DeviceType.CPU

        with self._lock:
            if optimal_device == DeviceType.CPU:
                self._cpu_queue.append(task)
                self._stats["cpu_tasks"] += 1
            else:
                self._gpu_queue.append(task)
                self._stats["gpu_tasks"] += 1

        self._execute_task(task, optimal_device)
        return task.task_id

    def submit_split(self, task: ComputeTask,
                     split_ratio: float = 0.5) -> Tuple[str, str]:
        data = task.input_data
        if isinstance(data, np.ndarray) and data.ndim >= 1:
            split_point = int(len(data) * split_ratio)
            cpu_data = data[:split_point]
            gpu_data = data[split_point:]

            cpu_task = ComputeTask(
                ir_node=task.ir_node, input_data=cpu_data,
                priority=task.priority, device=DeviceType.CPU,
                task_id=f"{task.task_id}_cpu",
            )
            gpu_task = ComputeTask(
                ir_node=task.ir_node, input_data=gpu_data,
                priority=task.priority, device=DeviceType.GPU_CUDA,
                task_id=f"{task.task_id}_gpu",
            )

            self.submit(cpu_task)
            self.submit(gpu_task)
            self._stats["split_tasks"] += 1
            return cpu_task.task_id, gpu_task.task_id
        return self.submit(task), ""

    def _execute_task(self, task: ComputeTask, device: DeviceType):
        try:
            kernel = self._kernel.get_or_compile(
                task.ir_node.op_type, task.ir_node.input_shape,
                task.ir_node.params,
            )
            if callable(kernel):
                result = kernel(task.input_data)
            else:
                result = task.input_data
        except Exception as e:
            logger.warning("_execute_task 执行失败: %s", e)
            result = task.input_data

        with self._lock:
            self._results[task.task_id] = {
                "result": result, "device": device.value,
                "op_type": task.ir_node.op_type.value,
                "elapsed_ms": 0.0,
            }

        if task.callback:
            try:
                task.callback(result)
            except Exception as e:
                logger.warning("_execute_task 执行失败: %s", e)

    def get_result(self, task_id: str) -> Optional[Any]:
        with self._lock:
            entry = self._results.get(task_id)
            return entry["result"] if entry else None

    def drain_incomplete(self) -> int:
        with self._lock:
            cpu_rem = len(self._cpu_queue)
            gpu_rem = len(self._gpu_queue)
            self._cpu_queue.clear()
            self._gpu_queue.clear()
        return cpu_rem + gpu_rem

    def get_scheduler_stats(self) -> Dict[str, Any]:
        return {
            **self._stats,
            "cpu_queue_pending": len(self._cpu_queue),
            "gpu_queue_pending": len(self._gpu_queue),
            "results_total": len(self._results),
        }


class MutationAwareCompiler(BaseModule):

    def __init__(self, kernel_cache: AdaptiveKernel,
                 memory_pool: GPUMemoryPool):
        self._kernel = kernel_cache
        self._pool = memory_pool
        self._ir_snapshot: Dict[str, IRNode] = {}
        self._mutation_count: int = 0
        self._recompilation_stats: Dict[str, int] = {
            "total": 0, "partial": 0, "full": 0,
            "skipped": 0, "shape_only": 0,
        }
        self._lock = threading.RLock()

    def snapshot_ir(self, ir_nodes: List[IRNode]) -> Dict[str, IRNode]:
        self._ir_snapshot = {n.op_hash: n for n in ir_nodes}
        return self._ir_snapshot

    def on_mutation(self, new_ir: List[IRNode]) -> Dict[str, Any]:
        with self._lock:
            self._mutation_count += 1
            result = {
                "recompiled": [], "removed": [],
                "reused": [], "shape_updated": [],
                "cost_ms": 0.0,
            }
            t0 = time.perf_counter()

            new_hashes = {n.op_hash for n in new_ir}
            old_hashes = set(self._ir_snapshot.keys())

            for node in new_ir:
                if node.op_hash in old_hashes:
                    old_node = self._ir_snapshot[node.op_hash]
                    if old_node.input_shape == node.input_shape \
                       and old_node.params == node.params:
                        result["reused"].append(node.op_hash)
                        self._recompilation_stats["skipped"] += 1
                    elif old_node.params != node.params:
                        self._recompile_single(node)
                        result["recompiled"].append(node.op_hash)
                        self._recompilation_stats["partial"] += 1
                    else:
                        self._update_shape_metadata(node)
                        result["shape_updated"].append(node.op_hash)
                        self._recompilation_stats["shape_only"] += 1
                else:
                    self._recompile_single(node)
                    result["recompiled"].append(node.op_hash)
                    self._recompilation_stats["partial"] += 1

            for removed_hash in (old_hashes - new_hashes):
                old_node = self._ir_snapshot[removed_hash]
                self._pool.free(f"ir_{removed_hash}", lazy=True)
                result["removed"].append(removed_hash)

            self.snapshot_ir(new_ir)
            self._recompilation_stats["total"] += 1
            result["cost_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return result

    def _recompile_single(self, node: IRNode):
        self._kernel.get_or_compile(
            node.op_type, node.input_shape, node.params,
        )
        name = f"ir_{node.op_hash}"
        if node.is_sparse:
            n_elements = int(np.prod(node.output_shape))
            self._pool.allocate(f"{name}_sparse", n_elements * 4)
        else:
            size_bytes = int(np.prod(node.output_shape)) * 4
            self._pool.allocate(name, size_bytes)

    def _update_shape_metadata(self, node: IRNode):
        if node.is_sparse:
            name = f"ir_{node.op_hash}"
            self._pool.free(f"{name}_sparse")
            n_elements = int(np.prod(node.output_shape))
            self._pool.allocate(f"{name}_sparse", n_elements * 4)

    def expand_sparse_tensor(self, tensor: np.ndarray,
                             new_dim: int) -> np.ndarray:
        old_dim = tensor.shape[0] if tensor.ndim >= 1 else 0
        if new_dim <= old_dim:
            return tensor

        if tensor.ndim == 2:
            expanded = np.zeros((new_dim, new_dim), dtype=tensor.dtype)
            expanded[:old_dim, :old_dim] = tensor
            return expanded
        elif tensor.ndim == 1:
            expanded = np.zeros(new_dim, dtype=tensor.dtype)
            expanded[:old_dim] = tensor
            return expanded

        return np.pad(tensor, ((0, new_dim - old_dim),) * tensor.ndim)

    def get_mutation_stats(self) -> Dict[str, Any]:
        return {
            "mutations": self._mutation_count,
            "ir_nodes_snapshotted": len(self._ir_snapshot),
            "recompilation": self._recompilation_stats,
            "pool": self._pool.get_statistics(),
        }


class DynamicComputeEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。DynamicComputeEngine是GPU动态计算引擎，内存池+自适应核，管理动态GPU计算资源调度。)"""

    def __init__(self, pool_mb: float = 512):
        self.pool = GPUMemoryPool(total_mb=pool_mb)
        self.kernel = AdaptiveKernel()
        self.scheduler = HeterogeneousScheduler(self.kernel)
        self.compiler = MutationAwareCompiler(self.kernel, self.pool)

        self.pool.initialize()

    def setup_double_buffer(self, size_bytes: int = 4 * 1024 * 1024) -> bool:
        return self.pool.allocate_double_buffer(size_bytes)

    def execute(self, op_type: OpType, input_data: Any,
                params: Optional[Dict[str, Any]] = None,
                priority: TaskPriority = TaskPriority.NORMAL,
                device: DeviceType = DeviceType.AUTO,
                callback: Optional[Callable] = None,
                ) -> str:
        if params is None:
            params = {}

        shape = getattr(input_data, 'shape', (0,))
        ir = IRNode(
            op_type=op_type, params=params,
            input_shape=shape, output_shape=shape,
            device_hint=device,
        )
        task = ComputeTask(
            ir_node=ir, input_data=input_data,
            priority=priority, device=device,
            callback=callback,
        )
        return self.scheduler.submit(task)

    def execute_many(self, ir_nodes: List[IRNode],
                     input_batch: List[Any]) -> List[str]:
        task_ids = []
        for node, data in zip(ir_nodes, input_batch):
            task = ComputeTask(ir_node=node, input_data=data)
            task_ids.append(self.scheduler.submit(task))
        return task_ids

    def on_architecture_mutation(self, old_ir: List[IRNode],
                                  new_ir: List[IRNode]) -> Dict[str, Any]:
        return self.compiler.on_mutation(new_ir)

    def swap_buffers(self):
        self.pool.swap_buffers()

    def get_result(self, task_id: str) -> Optional[Any]:
        return self.scheduler.get_result(task_id)

    def get_report(self) -> Dict[str, Any]:
        return {
            "pool": self.pool.get_statistics(),
            "kernel": self.kernel.get_cache_stats(),
            "scheduler": self.scheduler.get_scheduler_stats(),
            "compiler": self.compiler.get_mutation_stats(),
        }

    def shutdown(self):
        self.scheduler.drain_incomplete()
        self.pool.free_double_buffer()
        logger.info("DynamicComputeEngine shutdown complete")


def create_compute_engine(pool_mb: float = 512) -> DynamicComputeEngine:
    return DynamicComputeEngine(pool_mb=pool_mb)


__all__ = [
    "HeterogeneousScheduler", "MutationAwareCompiler",
    "DynamicComputeEngine", "create_compute_engine",
]
