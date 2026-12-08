"""天兵调度器 — 多级反馈队列 + 动态负载感知 + 加权公平排队"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from ._types import TaskPriority
from common.L3_0_base import BaseModule

logger = logging.getLogger(__name__)

PRIORITY_WEIGHTS: Dict[str, int] = {
    "high": 3,
    "medium": 2,
    "low": 1,
}

HIGH_DURATION_THRESHOLD: float = 10.0
MEDIUM_DURATION_THRESHOLD: float = 60.0

DEFAULT_MAX_CONCURRENT: int = 4


def _classify_priority(estimated_duration: float) -> str:
    if estimated_duration < HIGH_DURATION_THRESHOLD:
        return "high"
    elif estimated_duration < MEDIUM_DURATION_THRESHOLD:
        return "medium"
    return "low"


class TianbingScheduler(BaseModule):
    _tiandao_meta = {
        "name": "tianbing_scheduler",
        "brain_region": "presupplementary_motor",
        "brain_function": "前辅助运动区 — 多级反馈队列调度与负载感知",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "enqueue",
        "description": "多级反馈队列+动态负载感知+加权公平排队",
    }

    def __init__(self, max_concurrent: int = DEFAULT_MAX_CONCURRENT,
                 name: str = "tianbing_scheduler",
                 config: Dict[str, Any] = None):
        super().__init__(name=name, config=config or {})
        self._max_concurrent = max_concurrent
        self._high_queue: Deque[TaskPriority] = deque()
        self._medium_queue: Deque[TaskPriority] = deque()
        self._low_queue: Deque[TaskPriority] = deque()
        self._wip: Dict[str, TaskPriority] = {}
        self._task_index: Dict[str, TaskPriority] = {}
        self._completion_history: Deque[Tuple[float, float, bool]] = deque(
            maxlen=100)
        self._total_runs: int = 0
        self._total_failures: int = 0

    def _initialize(self):
        self._total_runs = 0
        self._total_failures = 0
        logger.info("%s 初始化完成，max_concurrent=%d",
                     self.name, self._max_concurrent)

    def enqueue(self, task: TaskPriority) -> str:
        auto_classified = _classify_priority(task.estimated_duration)
        task.priority = auto_classified
        pw = PRIORITY_WEIGHTS.get(auto_classified, 1)
        if task.estimated_duration <= 0:
            task.estimated_duration = 0.001
        task.weight = pw / task.estimated_duration
        task_id = task.task_id or f"task_{int(time.time() * 1000)}_{len(self._task_index)}"
        task.task_id = task_id

        self._task_index[task_id] = task
        queue = self._get_queue(auto_classified)
        queue.append(task)
        logger.debug("入队 task=%s priority=%s duration=%.2f weight=%.4f",
                     task_id, auto_classified, task.estimated_duration,
                     task.weight)
        return task_id

    def dequeue(self) -> Optional[TaskPriority]:
        if len(self._wip) >= self._max_concurrent:
            return None

        candidates: List[TaskPriority] = []
        for queue, qpriority in [
            (self._high_queue, "high"),
            (self._medium_queue, "medium"),
            (self._low_queue, "low"),
        ]:
            if queue:
                cand = self._select_best_from_queue(queue)
                candidates.append(cand)
                break
        if not candidates:
            return None

        task = candidates[0]
        self._remove_from_origin_queue(task)
        self._wip[task.task_id] = task
        self._total_runs += 1
        logger.info("出队 task=%s priority=%s weight=%.4f running=%d/%d",
                    task.task_id, task.priority, task.weight,
                    len(self._wip), self._max_concurrent)
        return task

    def complete(self, task_id: str, elapsed: float, success: bool = True):
        task = self._wip.pop(task_id, None)
        if task is None:
            logger.warning("完成未知任务: %s", task_id)
            return
        self._completion_history.append((elapsed, task.estimated_duration,
                                         success))
        if not success:
            self._total_failures += 1
        self._task_index.pop(task_id, None)
        logger.debug("完成任务 task=%s elapsed=%.2fs success=%s running=%d",
                     task_id, elapsed, success, len(self._wip))

    def get_load_score(self) -> float:
        running = len(self._wip)
        queue_depth = (
            len(self._high_queue)
            + len(self._medium_queue)
            + len(self._low_queue)
        )
        concurrency_ratio = running / max(self._max_concurrent, 1)
        avg_exec = 0.0
        if self._completion_history:
            avg_exec = sum(
                h[0] for h in self._completion_history
            ) / len(self._completion_history)
        failure_rate = 0.0
        if self._total_runs > 0:
            failure_rate = self._total_failures / self._total_runs

        norm_avg_exec = min(avg_exec / 120.0, 1.0)
        load = (
            0.40 * concurrency_ratio
            + 0.30 * min(queue_depth / 100.0, 1.0)
            + 0.20 * norm_avg_exec
            + 0.10 * failure_rate
        )
        return round(load, 4)

    def adjust_concurrency(self) -> int:
        load = self.get_load_score()
        if load < 0.3:
            new_cc = self._max_concurrent + 2
        elif load < 0.6:
            new_cc = self._max_concurrent + 1
        elif load < 0.8:
            new_cc = self._max_concurrent
        else:
            new_cc = max(1, self._max_concurrent - 1)

        new_cc = max(1, min(new_cc, self._max_concurrent * 2))
        if new_cc != self._max_concurrent:
            logger.info("并发度调整: %d → %d (load=%.4f)",
                        self._max_concurrent, new_cc, load)
            self._max_concurrent = new_cc
        return self._max_concurrent

    def workload_snapshot(self) -> Dict[str, Any]:
        return {
            "load_score": self.get_load_score(),
            "running": len(self._wip),
            "max_concurrent": self._max_concurrent,
            "high_pending": len(self._high_queue),
            "medium_pending": len(self._medium_queue),
            "low_pending": len(self._low_queue),
            "total_pending": (
                len(self._high_queue)
                + len(self._medium_queue)
                + len(self._low_queue)
            ),
            "total_runs": self._total_runs,
            "total_failures": self._total_failures,
            "failure_rate": (
                self._total_failures / max(self._total_runs, 1)
            ),
        }

    def _reset(self):
        self._high_queue.clear()
        self._medium_queue.clear()
        self._low_queue.clear()
        self._wip.clear()
        self._task_index.clear()
        self._completion_history.clear()
        self._total_runs = 0
        self._total_failures = 0

    def _get_queue(self, priority: str) -> Deque[TaskPriority]:
        if priority == "high":
            return self._high_queue
        elif priority == "medium":
            return self._medium_queue
        return self._low_queue

    def _select_best_from_queue(
            self, queue: Deque[TaskPriority]) -> TaskPriority:
        if not queue:
            raise IndexError("空队列")
        best_idx = 0
        best_weight = queue[0].weight
        best_ts = queue[0].enqueue_time
        for i, t in enumerate(queue):
            if t.weight > best_weight or (
                    t.weight == best_weight and t.enqueue_time < best_ts):
                best_weight = t.weight
                best_ts = t.enqueue_time
                best_idx = i
        return queue[best_idx]

    def _remove_from_origin_queue(self, task: TaskPriority):
        for dq in [self._high_queue, self._medium_queue, self._low_queue]:
            try:
                dq.remove(task)
                return
            except ValueError:
                continue


__all__ = [
    "TaskPriority",
    "TianbingScheduler",
]
