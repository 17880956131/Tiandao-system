"""
状态机 Mixin — 给任意类添加状态管理能力

提炼天兵代理、天牢囚犯、天工任务等有状态实体的共同模式：
- 状态字段 + 状态流转验证
- 状态历史记录
- 时间戳追踪（创建/开始/结束）
- 错误记录
- 进度追踪
- 便捷状态判断方法

用法:
    class TianbingAgent(BaseStatefulMixin):
        VALID_STATUSES = {"initialized", "running", "completed", "failed", "destroyed"}

        def __init__(self, agent_id, task):
            self._init_state("initialized", entity_id=agent_id)
            self.task = task
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set


class BaseStatefulMixin:
    """状态机 Mixin

    为任意类添加状态管理能力，适用于有生命周期的业务实体。

    子类需设置：
        VALID_STATUSES: 合法状态集合（可选，不设则不验证）

    子类调用：
        self._init_state(initial_status, entity_id=...)  # 初始化状态
    """

    VALID_STATUSES: Optional[Set[str]] = None

    def _init_state(
        self,
        initial_status: str = "initialized",
        entity_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """初始化状态系统 — 子类 __init__ 中调用

        Args:
            initial_status: 初始状态
            entity_id: 实体ID
            metadata: 附加元数据
        """
        self._status = initial_status
        self._status_history: List[tuple] = [(initial_status, time.time())]
        self._entity_id = entity_id
        self._created_at: float = time.time()
        self._started_at: Optional[float] = None
        self._ended_at: Optional[float] = None
        self._progress: float = 0.0
        self._error_list: List[str] = []
        self._state_metadata: Dict[str, Any] = metadata or {}

    @property
    def status(self) -> str:
        return self._status

    @status.setter
    def status(self, new_status: str) -> None:
        """设置状态，自动验证和记录历史"""
        if self.VALID_STATUSES and new_status not in self.VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{new_status}', "
                f"must be one of {sorted(self.VALID_STATUSES)}"
            )
        self._status = new_status
        self._status_history.append((new_status, time.time()))
        if new_status in ("running", "active", "processing", "analyzing",
                          "executing", "validating"):
            if self._started_at is None:
                self._started_at = time.time()
        if new_status in ("completed", "failed", "done", "finished",
                          "skipped", "destroyed"):
            self._ended_at = time.time()
            if new_status in ("completed", "done", "finished"):
                self._progress = 1.0

    @property
    def created_at(self) -> float:
        return self._created_at

    @property
    def started_at(self) -> Optional[float]:
        return self._started_at

    @property
    def ended_at(self) -> Optional[float]:
        return self._ended_at

    @property
    def progress(self) -> float:
        return self._progress

    @progress.setter
    def progress(self, value: float) -> None:
        self._progress = max(0.0, min(1.0, float(value)))

    @property
    def errors(self) -> List[str]:
        return list(self._error_list)

    @property
    def uptime(self) -> float:
        end = self._ended_at or time.time()
        return end - self._created_at

    def add_error(self, error: str) -> None:
        """记录一个错误"""
        self._error_list.append(error)

    def has_errors(self) -> bool:
        return len(self._error_list) > 0

    def is_status(self, *statuses: str) -> bool:
        """检查是否处于任一状态"""
        return self._status in statuses

    def is_completed(self) -> bool:
        return self._status in ("completed", "done", "finished")

    def is_failed(self) -> bool:
        return self._status == "failed"

    def is_running(self) -> bool:
        return self._status in ("running", "active", "processing",
                                "analyzing", "executing", "validating",
                                "retrying")

    def is_pending(self) -> bool:
        return self._status in ("pending", "initialized", "created")

    def is_ended(self) -> bool:
        return self._status in ("completed", "failed", "done", "finished",
                                "skipped", "destroyed", "dead")

    def get_status_history(self) -> List[Dict[str, Any]]:
        """获取状态历史"""
        return [
            {"status": s, "time": t}
            for s, t in self._status_history
        ]

    def state_to_dict(self) -> Dict[str, Any]:
        """状态相关的标准化序列化"""
        return {
            "id": getattr(self, '_entity_id', ''),
            "status": self._status,
            "progress": round(self._progress, 3),
            "created_at": self._created_at,
            "started_at": self._started_at,
            "ended_at": self._ended_at,
            "uptime_s": round(self.uptime, 2),
            "error_count": len(self._error_list),
            "has_errors": self.has_errors(),
        }
