from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.research.waves.priority_types import (
    WavePriorityLevel,
    PriorityTask,
)

logger = logging.getLogger(__name__)


class WavePriorityScheduler(BaseModule):

    def __init__(self, wave_belt: Any = None,
                  triple_verification: Any = None,
                  max_queue_size: int = 256,
                  theta_boost: float = 2.0,
                  beta_boost: float = 1.5,
                  default_timeout_ms: float = 5000.0):
        self._belt = wave_belt
        self._triple = triple_verification
        self.max_queue_size = max_queue_size
        self.theta_boost = theta_boost
        self.beta_boost = beta_boost
        self.default_timeout_ms = default_timeout_ms

        self._task_queue: List[PriorityTask] = []
        self._completed: List[PriorityTask] = []
        self._wave_state: Dict[str, Any] = {}
        self._execution_log: List[Dict] = []
        self._max_log = 500

        self._line_weights: Dict[str, float] = {
            "cognitive_frequency": 1.0,
            "knowledge_graph": 1.0,
            "neural_circuit": 1.0,
            "spatial_line": 1.0,
        }

    def bind_wave_belt(self, belt: Any):
        self._belt = belt
        if belt and hasattr(belt, "get_wave_statistics"):
            self._wave_state = belt.get_wave_statistics()

    def bind_triple_verification(self, triple: Any):
        self._triple = triple

    def refresh_wave_state(self):
        if not self._belt:
            return
        if hasattr(self._belt, "get_wave_statistics"):
            self._wave_state = self._belt.get_wave_statistics()

    def _compute_wave_priority(self, line_type: str) -> WavePriorityLevel:
        self.refresh_wave_state()
        theta_ratio = self._wave_state.get("theta_forward_ratio", 0.0)
        beta_ratio = self._wave_state.get("beta_backward_ratio", 0.0)
        coupling = self._wave_state.get("coupling_avg", 1.0)
        mem_update = self._wave_state.get("memory_update_avg", 0.0)

        if theta_ratio > 0.4:
            if line_type == "cognitive_frequency":
                return WavePriorityLevel.CRITICAL
            if line_type in ("neural_circuit", "spatial_line"):
                return WavePriorityLevel.HIGH
            return WavePriorityLevel.MEDIUM

        if beta_ratio > 0.3 or coupling > 5.0:
            if line_type == "knowledge_graph":
                return WavePriorityLevel.HIGH
            if line_type in ("cognitive_frequency", "neural_circuit"):
                return WavePriorityLevel.MEDIUM
            return WavePriorityLevel.LOW

        if mem_update > 0.5:
            if line_type in ("knowledge_graph", "spatial_line"):
                return WavePriorityLevel.CRITICAL
            return WavePriorityLevel.HIGH

        base_priority = {
            "cognitive_frequency": WavePriorityLevel.HIGH,
            "knowledge_graph": WavePriorityLevel.MEDIUM,
            "neural_circuit": WavePriorityLevel.HIGH,
            "spatial_line": WavePriorityLevel.MEDIUM,
        }
        return base_priority.get(line_type, WavePriorityLevel.MEDIUM)

    def submit(self, task_id: str, line_type: str,
                 wave_band: str = "", data: Any = None,
                 callback: Optional[Callable] = None,
                 deadline_ms: float = 0.0) -> PriorityTask:
        priority = self._compute_wave_priority(line_type)
        if deadline_ms <= 0:
            deadline_ms = self.default_timeout_ms

        if wave_band == "theta" and self.theta_boost > 1.0:
            priority = WavePriorityLevel(
                max(1, priority.value - int(self.theta_boost)),
            )

        if wave_band == "beta" and self.beta_boost > 1.0:
            priority = WavePriorityLevel(
                max(1, priority.value - int(self.beta_boost)),
            )

        task = PriorityTask(
            task_id=task_id, line_type=line_type,
            wave_band=wave_band or self._guess_band(line_type),
            priority=priority, data=data, callback=callback,
            created_at=time.time() * 1000,
            deadline_ms=deadline_ms,
        )

        self._task_queue.append(task)
        self._task_queue.sort()

        while len(self._task_queue) > self.max_queue_size:
            self._task_queue.pop()

        return task

    def _guess_band(self, line_type: str) -> str:
        theta_lines = {"cognitive_frequency", "neural_circuit", "spatial_line"}
        beta_lines = {"knowledge_graph"}
        if line_type in theta_lines:
            return "theta"
        if line_type in beta_lines:
            return "beta"
        return "mixed"

    def dispatch(self, max_batch: int = 4) -> List[PriorityTask]:
        self.refresh_wave_state()
        dispatched: List[PriorityTask] = []
        now = time.time() * 1000
        expired: List[int] = []

        for i, task in enumerate(self._task_queue):
            if task.created_at + task.deadline_ms < now:
                expired.append(i)
                task.retry_count += 1
                if task.retry_count <= 2:
                    task.created_at = now
                    task.priority = WavePriorityLevel(
                        max(1, task.priority.value - 1),
                    )
                continue

            if len(dispatched) >= max_batch:
                break

            result = None
            if task.callback:
                try:
                    result = task.callback(task.data)
                except Exception as e:
                    logger.warning("任务 %s 执行失败: %s", task.task_id, e)
            dispatched.append(task)

            self._log_execution(task, result)

        for i in reversed(expired):
            if i < len(self._task_queue):
                expired_task = self._task_queue.pop(i)
                if expired_task.retry_count > 2:
                    self._completed.append(expired_task)

        self._task_queue = [t for t in self._task_queue
                             if t not in dispatched and t.retry_count <= 2]
        self._task_queue.sort()

        return dispatched

    def _log_execution(self, task: PriorityTask, result: Any):
        entry = {
            "ts": time.time(),
            "task_id": task.task_id,
            "line_type": task.line_type,
            "wave_band": task.wave_band,
            "priority": task.priority.name,
            "theta_ratio": self._wave_state.get("theta_forward_ratio", 0),
            "beta_ratio": self._wave_state.get("beta_backward_ratio", 0),
            "success": result is not None,
        }
        self._execution_log.append(entry)
        if len(self._execution_log) > self._max_log:
            self._execution_log = self._execution_log[-self._max_log:]

    def get_queue_statistics(self) -> Dict[str, Any]:
        queue_by_priority: Dict[str, int] = {}
        for t in self._task_queue:
            pname = t.priority.name
            queue_by_priority[pname] = queue_by_priority.get(pname, 0) + 1

        queue_by_band: Dict[str, int] = {}
        for t in self._task_queue:
            queue_by_band[t.wave_band] = queue_by_band.get(t.wave_band, 0) + 1

        return {
            "queue_size": len(self._task_queue),
            "completed_total": len(self._completed),
            "queue_by_priority": queue_by_priority,
            "queue_by_band": queue_by_band,
            "theta_ratio": self._wave_state.get("theta_forward_ratio", 0),
            "beta_ratio": self._wave_state.get("beta_backward_ratio", 0),
            "triple_bound": self._triple is not None,
            "line_weights": dict(self._line_weights),
        }

    def integrate_with_triple_verification(self,
                                            kg_data: Any = None,
                                            tf_data: Any = None,
                                            nn_data: Any = None,
                                            spatial_data: Any = None) -> Dict[str, Any]:
        results = {}

        if kg_data is not None:
            task = self.submit("triple_kg", "knowledge_graph",
                                 wave_band="beta", data=kg_data)
            results["kg"] = {"task": task.task_id, "priority": task.priority.name}

        if tf_data is not None:
            task = self.submit("triple_tf", "cognitive_frequency",
                                 wave_band="theta", data=tf_data)
            results["tf"] = {"task": task.task_id, "priority": task.priority.name}

        if nn_data is not None:
            task = self.submit("triple_nn", "neural_circuit",
                                 wave_band="theta", data=nn_data)
            results["nn"] = {"task": task.task_id, "priority": task.priority.name}

        if spatial_data is not None:
            task = self.submit("triple_spatial", "spatial_line",
                                 wave_band="theta", data=spatial_data)
            results["spatial"] = {"task": task.task_id, "priority": task.priority.name}

        dispatched = self.dispatch(max_batch=4)
        results["_dispatched"] = len(dispatched)
        results["_queue_remaining"] = len(self._task_queue)

        return results

    def get_wave_priority_report(self) -> Dict[str, Any]:
        self.refresh_wave_state()
        if not self._execution_log:
            return {"status": "no_data"}

        recent = self._execution_log[-100:]
        by_priority: Dict[str, int] = {}
        by_wave_band: Dict[str, List[str]] = {}
        for entry in recent:
            p = entry["priority"]
            by_priority[p] = by_priority.get(p, 0) + 1
            wb = entry["wave_band"]
            if wb not in by_wave_band:
                by_wave_band[wb] = []
            by_wave_band[wb].append(p)

        return {
            "wave_state": {
                "theta_ratio": self._wave_state.get("theta_forward_ratio", 0),
                "beta_ratio": self._wave_state.get("beta_backward_ratio", 0),
                "coupling_avg": self._wave_state.get("coupling_avg", 0),
                "memory_update_avg": self._wave_state.get("memory_update_avg", 0),
            },
            "priority_distribution": by_priority,
            "wave_band_priority": {
                k: max(set(v), key=v.count) if v else "N/A"
                for k, v in by_wave_band.items()
            },
            "total_executed": len(self._execution_log),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            **self.get_queue_statistics(),
            **self.get_wave_priority_report(),
            "theta_boost": self.theta_boost,
            "beta_boost": self.beta_boost,
            "max_queue_size": self.max_queue_size,
        }


__all__ = [
    "WavePriorityScheduler", "PriorityTask",
    "WavePriorityLevel",
]
