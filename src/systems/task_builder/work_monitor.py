# -*- coding: utf-8 -*-
"""
天工运行监视器 — 任务分解 + 子任务执行 + 进度跟踪
=====================================================

对标 Claude HUD 对"天工"的透明化增强:

  天工增强版:
    "◐ 天工: 优化Kernel [卷积3x3] | 硬件感知 → 约束解码 → MooreEval → 完成(3/4)"
    实质: 将天工的任务分解、子任务状态、执行进度可视化

  任务生命周期:
    PENDING → ANALYZING → EXECUTING → VALIDATING → COMPLETED
         ↘ FAILED (可重试)  → RETRYING → ...
         ↘ SKIPPED (跳过)

基类复用:
  - Subtask 继承 BaseStatefulMixin — 状态机/时间戳/错误记录
  - WorkTask 继承 BaseStatefulMixin — 任务级状态管理
  - WorkMonitor 组合 BaseEntityManager — 任务 CRUD/统计/历史
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from common.L3_0_base.base.module.module import BaseModule
from common.L3_0_base.base.stateful.mixin import BaseStatefulMixin
from common.L3_0_base.base.entity.manager import BaseEntityManager


class SubtaskStatus(Enum):
    PENDING = "pending"
    ANALYZING = "analyzing"
    EXECUTING = "executing"
    VALIDATING = "validating"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    SKIPPED = "skipped"


class Subtask(BaseStatefulMixin):
    """子任务 — 继承 BaseStatefulMixin 获得状态机能力"""

    VALID_STATUSES: Set[str] = {s.value for s in SubtaskStatus}

    def __init__(self, index: int, name: str):
        self._init_state(
            "pending",
            entity_id=f"subtask_{index}",
            metadata={"index": index, "name": name},
        )
        self.index = index
        self.name = name
        self.assigned_agent: str = ""
        self.retry_count: int = 0
        self.output: Dict[str, Any] = {}
        self.tool_calls: List[str] = []

    @property
    def subtask_status(self) -> SubtaskStatus:
        return SubtaskStatus(self._status)

    @subtask_status.setter
    def subtask_status(self, s: SubtaskStatus) -> None:
        self.status = s.value

    @property
    def elapsed_ms(self) -> float:
        end = self._ended_at or time.time()
        start = self._started_at or time.time()
        return (end - start) * 1000

    def start(self, agent: str = ""):
        self.status = "executing"
        self.assigned_agent = agent

    def complete(self, output: Dict = None):
        self.status = "completed"
        if output:
            self.output = output

    def fail(self, error: str = ""):
        self.status = "failed"
        if error:
            self.add_error(error)

    def retry(self):
        self.status = "retrying"
        self.retry_count += 1

    def skip(self, reason: str = ""):
        self.status = "skipped"
        if reason:
            self.add_error(reason)

    @property
    def error_message(self) -> str:
        return self._error_list[0] if self._error_list else ""

    def to_dict(self) -> Dict[str, Any]:
        d = self.state_to_dict()
        d.update({
            "index": self.index,
            "name": self.name,
            "agent": self.assigned_agent,
            "retries": self.retry_count,
            "elapsed_ms": round(self.elapsed_ms, 1),
        })
        return d


class WorkTask(BaseStatefulMixin):
    """工作任务 — 继承 BaseStatefulMixin 获得任务级状态管理"""

    VALID_STATUSES: Set[str] = {
        "pending", "running", "completed", "failed",
        "partial_failure", "skipped",
    }

    def __init__(self, task_id: str, name: str,
                 subtasks: List[Subtask] = None,
                 priority: str = "normal",
                 metadata: Dict[str, Any] = None):
        self._init_state("pending", entity_id=task_id)
        self.task_id = task_id
        self.name = name
        self.subtasks: List[Subtask] = subtasks or []
        self.priority = priority
        self.metadata: Dict[str, Any] = metadata or {}

    @property
    def progress(self) -> Tuple[int, int]:
        completed = sum(
            1 for s in self.subtasks
            if s.status in ("completed", "skipped")
        )
        return completed, len(self.subtasks)

    @property
    def progress_pct(self) -> float:
        total = len(self.subtasks)
        if total == 0:
            return 0.0
        completed, _ = self.progress
        return completed / total

    @property
    def active_subtask(self) -> Optional[Subtask]:
        for s in self.subtasks:
            if s.status in ("analyzing", "executing",
                             "validating", "retrying"):
                return s
        return None

    def elapsed_s(self) -> float:
        return self.uptime if self._started_at else 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = self.state_to_dict()
        completed, total = self.progress
        d.update({
            "task_id": self.task_id,
            "name": self.name,
            "priority": self.priority,
            "progress": f"{completed}/{total}",
            "progress_pct": round(self.progress_pct, 3),
            "subtasks": [s.to_dict() for s in self.subtasks],
        })
        return d


class _TaskManager(BaseEntityManager[WorkTask]):
    def _create_entity(self, entity_id: str, **kwargs) -> WorkTask:
        return WorkTask(
            task_id=entity_id,
            name=kwargs.get('name', ''),
            subtasks=kwargs.get('subtasks', []),
            priority=kwargs.get('priority', 'normal'),
            metadata=kwargs.get('metadata', {}),
        )


class WorkMonitor(BaseModule):
    """天工运行监视器 — 对标 Claude HUD tool activity + agent tracking

    核心功能:
      1. 任务分配与拆解: 将复杂任务分解为子任务队列
      2. 实时进度追踪: 每个子任务的开始/完成/失败状态
      3. 持久化审计: 任务日志 (可存入天牢)
      4. 四角验证触发: 关键子任务完成前可触发用户确认
    """

    _tiandao_meta = {
        "name": "work_monitor",
        "brain_region": "prefrontal_motor_planning",
        "brain_function": "前额叶运动规划 — 任务监控与进度跟踪",
        "role": "monitor",
        "trainable": False,
        "call_method": "add_task",
        "description": "任务分解+子任务执行+进度跟踪",
    }

    _STATUS_ICONS = {
        SubtaskStatus.PENDING:    "○",
        SubtaskStatus.ANALYZING:  "◎",
        SubtaskStatus.EXECUTING:  "◐",
        SubtaskStatus.VALIDATING: "◎",
        SubtaskStatus.COMPLETED:  "✓",
        SubtaskStatus.FAILED:     "✗",
        SubtaskStatus.RETRYING:   "↻",
        SubtaskStatus.SKIPPED:    "−",
    }

    def __init__(self, max_history: int = 100):
        super().__init__(name="tiangong_work_monitor")
        self._task_order: List[str] = []
        self._completed_tasks: deque = deque(maxlen=max_history)
        self._mgr = _TaskManager(
            name="tiangong_tasks",
            max_history=max_history,
            entity_id_prefix="task",
        )

    def assign_task(self, name: str,
                     subtask_names: List[str],
                     priority: str = "normal",
                     metadata: Dict = None) -> str:
        tid = uuid.uuid4().hex[:8]
        subtasks = [
            Subtask(index=i, name=sn)
            for i, sn in enumerate(subtask_names)
        ]
        self._mgr.deploy(
            entity_id=tid,
            name=name,
            subtasks=subtasks,
            priority=priority,
            metadata=metadata or {},
        )
        self._task_order.append(tid)
        return tid

    def start_task(self, task_id: str):
        task = self._get_task(task_id)
        task.status = "running"

    def update_subtask(self, task_id: str, subtask_index: int,
                        status: str, agent: str = "",
                        tool_call: str = "",
                        output: Dict = None,
                        error: str = "") -> None:
        task = self._get_task(task_id)
        st = task.subtasks[subtask_index]
        new_status = SubtaskStatus(status.lower())

        if new_status == SubtaskStatus.EXECUTING:
            st.start(agent)
            if tool_call:
                st.tool_calls.append(tool_call)
        elif new_status == SubtaskStatus.COMPLETED:
            st.complete(output)
        elif new_status == SubtaskStatus.FAILED:
            st.fail(error)
        elif new_status == SubtaskStatus.RETRYING:
            st.retry()
            if tool_call:
                st.tool_calls.append(tool_call)
        elif new_status == SubtaskStatus.SKIPPED:
            st.skip(error)
        else:
            st.status = new_status.value

        if tool_call and new_status not in (
            SubtaskStatus.EXECUTING, SubtaskStatus.RETRYING,
        ):
            st.tool_calls.append(tool_call)

        if task.progress_pct >= 1.0:
            task.status = "completed"
            self._completed_tasks.append(task)
            self._mgr.destroy(task_id, record_history=False)
            if task_id in self._task_order:
                self._task_order.remove(task_id)
            self._mgr.record_completion(task, success=True)

        failed_count = sum(
            1 for s in task.subtasks
            if s.status == "failed"
        )
        if failed_count > 0 and task.status == "running":
            task.status = "partial_failure"

    def get_task_progress(self, task_id: str) -> Dict[str, Any]:
        task = self._find_task(task_id)
        completed, total = task.progress
        active = task.active_subtask

        return {
            "task_id": task_id,
            "name": task.name,
            "status": task.status,
            "progress": f"{completed}/{total}",
            "progress_pct": round(task.progress_pct, 3),
            "elapsed_s": round(task.elapsed_s(), 1),
            "active_subtask": {
                "index": active.index,
                "name": active.name,
                "status": active.status,
                "agent": active.assigned_agent,
                "tool_call": (
                    active.tool_calls[-1] if active.tool_calls else ""
                ),
                "elapsed_ms": round(active.elapsed_ms, 0)
                if active.is_running() else 0,
            } if active else None,
            "subtasks": [s.to_dict() for s in task.subtasks],
        }

    def render_hud_line(self, task_id: str) -> str:
        task = self._find_task(task_id)
        completed, total = task.progress

        parts = [f"◐ 天工: {task.name}"]
        for s in task.subtasks:
            try:
                s_enum = SubtaskStatus(s.status)
                icon = self._STATUS_ICONS.get(s_enum, "?")
            except ValueError:
                icon = "?"
            parts.append(f"{icon} {s.name}")

        parts.append(f"({completed}/{total})")
        return " | ".join(parts)

    def render_all_active(self) -> List[str]:
        lines = []
        for tid in self._task_order:
            if self._mgr.get(tid):
                lines.append(self.render_hud_line(tid))
        return lines

    def get_active_count(self) -> int:
        return self._mgr.count()

    def get_all_tasks_summary(self) -> Dict[str, Any]:
        stats = self._mgr.get_manager_stats()
        completed_today = len([
            t for t in self._completed_tasks
            if time.time() - t.ended_at < 86400
        ]) if self._completed_tasks else 0

        total_subtasks = sum(
            len(t.subtasks) for t in self._mgr.list_all()
        )
        completed_subtasks = sum(
            sum(1 for s in t.subtasks
                if s.status in ("completed", "skipped"))
            for t in self._mgr.list_all()
        )

        return {
            "active_tasks": stats["total_active"],
            "completed_today": completed_today,
            "active_task_names": [t.name for t in self._mgr.list_all()],
            "overall_subtask_progress": f"{completed_subtasks}/{total_subtasks}",
        }

    def create_audit_log(self, task_id: str) -> Dict[str, Any]:
        task = self._find_task(task_id)
        return {
            "task_id": task.task_id,
            "name": task.name,
            "created_at": task.created_at,
            "started_at": task.started_at,
            "completed_at": task.ended_at,
            "total_elapsed_s": round(task.elapsed_s(), 3),
            "priority": task.priority,
            "subtasks": [
                {
                    "index": s.index, "name": s.name,
                    "status": s.status,
                    "agent": s.assigned_agent,
                    "elapsed_ms": round(s.elapsed_ms, 1),
                    "retries": s.retry_count,
                    "tool_calls": s.tool_calls,
                    "error": s.error_message,
                    "output_keys": list(s.output.keys()) if s.output else [],
                }
                for s in task.subtasks
            ],
            "metadata": task.metadata,
        }

    def request_user_confirmation(self, task_id: str,
                                    subtask_index: int,
                                    message: str) -> Dict[str, Any]:
        task = self._get_task(task_id)
        st = task.subtasks[subtask_index]
        st.status = "validating"

        return {
            "task_id": task_id,
            "subtask_index": subtask_index,
            "subtask_name": st.name,
            "message": message,
            "timestamp": time.time(),
            "requires_confirmation": True,
            "confirm_action": f"approve_{task_id}_{subtask_index}",
            "reject_action": f"reject_{task_id}_{subtask_index}",
        }

    def apply_user_feedback(self, task_id: str,
                              subtask_index: int,
                              approved: bool,
                              reason: str = "") -> None:
        task = self._get_task(task_id)
        st = task.subtasks[subtask_index]

        if approved:
            st.status = "executing"
        else:
            st.fail(f"用户否决: {reason}")

        task.metadata["last_user_feedback"] = {
            "subtask": subtask_index,
            "approved": approved,
            "reason": reason,
            "at": time.time(),
        }

    def _get_task(self, task_id: str) -> WorkTask:
        task = self._mgr.get(task_id)
        if task is None:
            raise KeyError(f"任务不存在: {task_id}")
        return task

    def _find_task(self, task_id: str) -> WorkTask:
        task = self._mgr.get(task_id)
        if task:
            return task
        for t in self._completed_tasks:
            if t.task_id == task_id:
                return t
        raise KeyError(f"任务不存在: {task_id}")

    def get_statistics(self) -> Dict[str, Any]:
        stats = self._mgr.get_manager_stats()
        return {
            "monitor_count": stats["total_deployed"],
            "active_tasks": stats["total_active"],
            "completed_tasks": stats["total_completed"],
            "total_subtasks_in_progress": sum(
                len(t.subtasks) for t in self._mgr.list_all()
            ),
        }


__all__ = [
    "WorkMonitor", "WorkTask", "Subtask", "SubtaskStatus",
]
