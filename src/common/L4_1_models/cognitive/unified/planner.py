# -*- coding: utf-8 -*-
"""
统一规划器模块 - 精简版

整合动作规划和任务规划功能
数据类已拆分到 planner_types.py
"""

import numpy as np
import time
import uuid
from typing import Dict, Any, List, Optional, Tuple


from common.L3_0_base import BaseModule
class UnifiedPlanner(BaseModule):
    """统一规划器"""

    def __init__(self, mode: str = "action", config: Optional[Dict] = None):
        self.mode = mode
        self.config = config or {}

        if mode == "action":
            self._initialize_action_planner()
        else:
            self._initialize_task_planner()

    def _initialize_action_planner(self):
        self.feature_dim = self.config.get('feature_dim', 256)
        self.device = 'cpu'
        self.model = self._build_action_model()
        self.is_initialized = False
        self.action_types = ['mouse', 'keyboard', 'render', 'system']

    def _initialize_task_planner(self):
        # [修复 2026-08-17 懒加载死引用] .planner_types 无实现 → 真实落点
        from common.L1_0_definitions.types.planner_types import (
            PlannedTask, TimeInterval, PlanningResult)
        self.tasks: Dict[str, PlannedTask] = {}
        self.time_intervals: List[TimeInterval] = []
        self.schedule_history: List[PlanningResult] = []
        self.max_history_size = 1000

    def _build_action_model(self):
        """构建动作规划模型"""
        class ActionModel(BaseModule):
            def __init__(self, input_dim, output_dim):
                self.weights1 = np.random.randn(input_dim, 512) * 0.01
                self.weights2 = np.random.randn(512, 256) * 0.01
                self.weights3 = np.random.randn(256, output_dim) * 0.01

            def __call__(self, x):
                x = np.dot(x, self.weights1)
                x = np.maximum(0, x)
                x = np.dot(x, self.weights2)
                x = np.maximum(0, x)
                return np.dot(x, self.weights3)
        return ActionModel(self.feature_dim, 128)

    def initialize(self):
        if self.mode == "action":
            self.is_initialized = True
        return True

    def generate_action(self, fused_features: Dict[str, Any]) -> np.ndarray:
        if self.mode != "action":
            raise ValueError("当前模式不是动作规划模式")
        if not self.is_initialized:
            self.initialize()
        features = fused_features if isinstance(fused_features, np.ndarray) else \
            fused_features.get('visual_features', np.zeros(self.feature_dim))
        return self.model(features)

    def generate_action_sequence(self, fused_features: Dict[str, Any],
                                 sequence_length: int = 3) -> List[np.ndarray]:
        return [self.generate_action(fused_features) for _ in range(sequence_length)]

    def create_task(self, name: str, description: str, priority: int = 2,
                    estimated_duration: float = 3600.0,
                    dependencies: List[str] = None) -> 'PlannedTask':
        # [修复 2026-08-17 懒加载死引用] .planner_types 无实现 → 真实落点
        from common.L1_0_definitions.types.planner_types import PlannedTask
        if self.mode != "task":
            raise ValueError("当前模式不是任务规划模式")
        task = PlannedTask(
            id=f"planned_task_{uuid.uuid4().hex[:8]}",
            name=name, description=description, priority=priority,
            estimated_duration=estimated_duration,
            dependencies=dependencies or [])
        self.tasks[task.id] = task
        return task

    def add_time_interval(self, start_time: float, end_time: float,
                          description: Optional[str] = None) -> 'TimeInterval':
        # [修复 2026-08-17 懒加载死引用] .planner_types 无实现 → 真实落点
        from common.L1_0_definitions.types.planner_types import (
            TimeInterval, TimePoint)
        import datetime
        interval = TimeInterval(
            start=TimePoint(start_time, datetime.datetime.fromtimestamp(start_time), description),
            end=TimePoint(end_time, datetime.datetime.fromtimestamp(end_time), description))
        self.time_intervals.append(interval)
        return interval

    def schedule_task(self, task_id: str, time_interval: Optional['TimeInterval'] = None) -> bool:
        if task_id not in self.tasks:
            return False
        task = self.tasks[task_id]
        if time_interval:
            if any(ti.overlaps_with(time_interval) for ti in self.time_intervals if ti.is_allocated):
                return False
            task.time_interval = time_interval
            time_interval.is_allocated = True
            time_interval.allocated_task = task_id
        task.status = "scheduled"
        return True

    def plan_schedule(self, task_ids: List[str]) -> 'PlanningResult':
        # [修复 2026-08-17 懒加载死引用] .planner_types 无实现 → 真实落点
        from common.L1_0_definitions.types.planner_types import (
            TimeInterval, TimePoint, PlanningResult)
        import datetime
        tasks_to_plan = [self.tasks[tid] for tid in task_ids if tid in self.tasks]
        tasks_to_plan.sort(key=lambda t: t.priority, reverse=True)
        planned_tasks, schedule, conflicts = [], {}, []

        for task in tasks_to_plan:
            interval = TimeInterval(
                start=TimePoint(time.time(), datetime.datetime.now()),
                end=TimePoint(time.time() + task.estimated_duration, None))
            if self.schedule_task(task.id, interval):
                planned_tasks.append(task)
                schedule[task.id] = task.time_interval
            else:
                conflicts.append(f"任务 {task.id} 规划失败")

        result = PlanningResult(
            success=len(conflicts) == 0,
            tasks=planned_tasks, conflicts=conflicts, schedule=schedule)
        self._record_schedule_history(result)
        return result

    def get_task_schedule(self, task_id: str) -> Optional['TimeInterval']:
        return self.tasks.get(task_id, None) and self.tasks[task_id].time_interval

    def get_schedule_by_time(self, start_time: float, end_time: float) -> List[Tuple[str, 'TimeInterval']]:
        return [(tid, t.time_interval) for tid, t in self.tasks.items()
                if t.time_interval and t.time_interval.start.timestamp >= start_time
                and t.time_interval.end.timestamp <= end_time]

    def get_task(self, task_id: str) -> Optional['PlannedTask']:
        return self.tasks.get(task_id)

    def list_tasks(self, status: Optional[str] = None) -> List['PlannedTask']:
        return [t for t in self.tasks.values() if not status or t.status == status]

    def get_system_status(self) -> Dict[str, Any]:
        if self.mode == "action":
            return {'feature_dim': self.feature_dim, 'device': self.device,
                    'is_initialized': self.is_initialized, 'action_types': self.action_types}
        status = {'total_tasks': len(self.tasks), 'tasks_by_status': {},
                  'total_time_intervals': len(self.time_intervals),
                  'allocated_intervals': 0, 'available_intervals': 0}
        for t in self.tasks.values():
            status['tasks_by_status'][t.status] = status['tasks_by_status'].get(t.status, 0) + 1
        for ti in self.time_intervals:
            if ti.is_allocated:
                status['allocated_intervals'] += 1
            else:
                status['available_intervals'] += 1
        return status

    def _record_schedule_history(self, result: 'PlanningResult'):
        if self.mode != "task":
            return
        self.schedule_history.append(result)
        if len(self.schedule_history) > self.max_history_size:
            self.schedule_history = self.schedule_history[-self.max_history_size:]

    def clear_completed_tasks(self):
        if self.mode != "task":
            return
        completed = [tid for tid, t in self.tasks.items() if t.status in ["completed", "failed"]]
        for tid in completed:
            del self.tasks[tid]

    def predict_task_completion(self, task_id: str) -> Dict[str, Any]:
        if task_id not in self.tasks:
            return {"error": f"任务 {task_id} 不存在"}
        task = self.tasks[task_id]
        if task.status == "completed":
            return {"status": "completed", "completed_at": task.completed_at,
                    "actual_duration": task.actual_duration}
        if task.status == "running":
            elapsed = time.time() - task.started_at
            return {"status": "running", "progress": elapsed / task.estimated_duration,
                    "remaining_time": task.estimated_duration - elapsed}
        return {"status": task.status, "estimated_duration": task.estimated_duration}

    def get_model_info(self) -> Dict[str, Any]:
        if self.mode == "action":
            return {'feature_dim': self.feature_dim, 'device': self.device,
                    'is_initialized': self.is_initialized}
        return {'total_tasks': len(self.tasks), 'total_time_intervals': len(self.time_intervals)}


def get_planner(mode: str = "action", config: Optional[Dict] = None) -> UnifiedPlanner:
    return UnifiedPlanner(mode=mode, config=config)


def create_task_planner() -> UnifiedPlanner:
    return UnifiedPlanner(mode="task")


__all__ = [
    'UnifiedPlanner', 'get_planner', 'create_task_planner'
]




def __getattr__(name):
    """延迟加载类型和子模块"""
    if name in ('PlannerMode', 'TimePoint', 'TimeInterval', 'PlannedTask', 'PlanningResult'):
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
