# -*- coding: utf-8 -*-
"""
Base Agent 基类

定义智能体的通用模式：
- 多级记忆 (TieredMemory: WORKING/TASK/LONGTERM/HARDENED)
- 优先级任务 (PriorityTask)
- 反思机制 (ReflectionTrace)
- 消息队列 (AgentMessage)

所有 Agent 类都应该继承此基类。
"""

from __future__ import annotations

import hashlib
import heapq
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule


logger = logging.getLogger(__name__)


from common.L1_0_definitions.types.hardware.aware_types import MemoryTier


class AgentTaskStatus(Enum):
    """任务状态"""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    RETRYING = "retrying"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


class ReflectionVerdict(Enum):
    """反思裁决"""
    PROCEED = "proceed"
    ADJUST = "adjust"
    RETRY = "retry"
    ABORT = "abort"


@dataclass
class PriorityTask:
    """优先级任务"""
    priority: float
    task_id: str
    action: str
    args: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    status: AgentTaskStatus = field(default_factory=lambda: AgentTaskStatus.PENDING)
    dependencies: List[str] = field(default_factory=list)
    retries: int = 0
    max_retries: int = 3
    result: Any = None
    error: str = ""
    callback: 'Any' = None
    data: 'Any' = None
    deadline_ms: 'Any' = None
    line_type: 'Any' = None
    metadata: 'Any' = None
    retry_count: 'Any' = None
    wave_band: 'Any' = None

    def __lt__(self, other: PriorityTask) -> bool:
        return self.priority > other.priority


@dataclass
class MemoryEntry:
    """记忆条目"""
    content: str
    tier: MemoryTier
    importance: float
    source: str
    timestamp: float
    access_count: int = 0
    activation_count: int = 0
    last_accessed: float = 0.0
    related_entries: List[str] = field(default_factory=list)
    hash_id: str = ""

    def __post_init__(self):
        if not self.hash_id:
            self.hash_id = hashlib.sha256(
                f"{self.content}{self.timestamp}".encode()).hexdigest()[:12]


@dataclass
class ReflectionTrace:
    """反思追踪"""
    step: int
    action: str
    expected: str
    actual: str
    verdict: ReflectionVerdict
    correction: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class AgentMessage:
    """智能体消息"""
    msg_id: str
    sender: str
    receiver: str
    msg_type: str
    content: Dict[str, Any]
    priority: float = 0.5
    timestamp: float = field(default_factory=time.time)


class TieredMemoryAgent(BaseModule):
    """
    多级记忆系统

    管理 WORKING/TASK/LONGTERM/HARDENED 四个层级的记忆，
    支持遗忘机制和重要度驱动的记忆巩固。
    """

    def __init__(
        self,
        max_working: int = 20,
        max_task: int = 50,
        max_longterm: int = 500,
        max_hardened: int = 100,
        forget_working: float = 0.05,
        forget_task: float = 0.02,
        forget_longterm: float = 0.005,
        name: str = "TieredMemory",
    ):
        super().__init__(name=name)
        self._tiers: Dict[MemoryTier, Dict[str, MemoryEntry]] = {
            MemoryTier.WORKING: {},
            MemoryTier.TASK: {},
            MemoryTier.LONGTERM: {},
            MemoryTier.HARDENED: {},
        }
        self._max: Dict[MemoryTier, int] = {
            MemoryTier.WORKING: max_working,
            MemoryTier.TASK: max_task,
            MemoryTier.LONGTERM: max_longterm,
            MemoryTier.HARDENED: max_hardened,
        }
        self._forget: Dict[MemoryTier, float] = {
            MemoryTier.WORKING: forget_working,
            MemoryTier.TASK: forget_task,
            MemoryTier.LONGTERM: forget_longterm,
            MemoryTier.HARDENED: 0.0,
        }

    def add(self, entry: MemoryEntry) -> None:
        """添加记忆条目"""
        tier = entry.tier
        if len(self._tiers[tier]) >= self._max[tier]:
            self._evict(tier)
        self._tiers[tier][entry.hash_id] = entry

    def get(self, hash_id: str) -> Optional[MemoryEntry]:
        """获取记忆条目"""
        for tier_data in self._tiers.values():
            if hash_id in tier_data:
                entry = tier_data[hash_id]
                entry.last_accessed = time.time()
                entry.access_count += 1
                return entry
        return None

    def _evict(self, tier: MemoryTier) -> None:
        """驱逐最低重要度的记忆"""
        if not self._tiers[tier]:
            return
        entries = list(self._tiers[tier].values())
        entries.sort(key=lambda e: e.importance)
        self._tiers[tier].pop(entries[0].hash_id, None)

    def get_stats(self) -> Dict[str, int]:
        """获取统计信息"""
        return {tier.value: len(self._tiers[tier]) for tier in MemoryTier}


class BaseAgent(BaseModule):
    """
    智能体基类

    定义通用智能体接口：
    - 多级记忆管理
    - 优先级任务调度
    - 反思机制
    - 消息队列

    子类需要实现：
    - _execute_action: 执行具体动作
    - _reflect: 反思逻辑
    """

    def __init__(
        self,
        name: str = "BaseAgent",
        max_working: int = 20,
        max_task: int = 50,
        max_longterm: int = 500,
        max_hardened: int = 100,
        reflection_chain_depth: int = 3,
        msg_queue_size: int = 100,
    ):
        super().__init__(name=name)
        # 记忆系统
        self.memory = TieredMemoryAgent(
            max_working=max_working,
            max_task=max_task,
            max_longterm=max_longterm,
            max_hardened=max_hardened,
            name=f"{name}_memory",
        )
        # 任务队列
        self._task_queue: List[PriorityTask] = []
        # 反思追踪
        self._reflection_chain: List[ReflectionTrace] = []
        self._reflection_depth = reflection_chain_depth
        # 消息队列
        self._message_queue: deque = deque(maxlen=msg_queue_size)
        # 统计
        self._total_tasks = 0
        self._successful_tasks = 0

    @property
    def pending_tasks(self) -> int:
        """待处理任务数"""
        return len(self._task_queue)

    def add_task(self, task: PriorityTask) -> None:
        """添加任务到队列"""
        heapq.heappush(self._task_queue, task)

    def pop_task(self) -> Optional[PriorityTask]:
        """弹出最高优先级任务"""
        try:
            return heapq.heappop(self._task_queue)
        except IndexError:
            return None

    def send_message(self, msg: AgentMessage) -> None:
        """发送消息"""
        self._message_queue.append(msg)

    def receive_message(self) -> Optional[AgentMessage]:
        """接收消息"""
        try:
            return self._message_queue.popleft()
        except IndexError:
            return None

    def add_reflection(self, trace: ReflectionTrace) -> None:
        """添加反思追踪"""
        self._reflection_chain.append(trace)
        if len(self._reflection_chain) > self._reflection_depth * 10:
            self._reflection_chain = self._reflection_chain[-self._reflection_depth * 3:]

    def get_recent_reflections(self, count: int = 3) -> List[ReflectionTrace]:
        """获取最近的反思"""
        return self._reflection_chain[-count:]

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_tasks": self._total_tasks,
            "successful_tasks": self._successful_tasks,
            "pending_tasks": self.pending_tasks,
            "memory_stats": self.memory.get_stats(),
            "reflection_count": len(self._reflection_chain),
        }

    def update(self, observation: Any) -> Dict[str, Any]:
        """
        主更新循环

        Args:
            observation: 当前观测

        Returns:
            执行结果字典
        """
        # 1. 处理消息
        msg = self.receive_message()
        if msg:
            self._handle_message(msg)

        # 2. 获取任务
        task = self.pop_task()
        if not task:
            return {"status": "idle"}

        # 3. 执行前反思
        if self._reflection_chain:
            recent = self.get_recent_reflections()
            if recent and recent[-1].verdict == ReflectionVerdict.ABORT:
                task.status = AgentTaskStatus.CANCELLED
                return {"status": "aborted", "task_id": task.task_id}

        # 4. 执行任务
        task.status = AgentTaskStatus.RUNNING
        self._total_tasks += 1

        try:
            result = self._execute_action(task, observation)
            task.status = AgentTaskStatus.SUCCESS
            task.result = result
            self._successful_tasks += 1

            # 5. 执行后反思
            self._reflect(task, result)

            return {"status": "success", "task_id": task.task_id, "result": result}
        except Exception as e:
            task.status = AgentTaskStatus.FAILED
            task.error = str(e)
            logger.exception(f"Task {task.task_id} failed")
            return {"status": "failed", "task_id": task.task_id, "error": str(e)}

    def _handle_message(self, msg: AgentMessage) -> None:
        """处理收到的消息（子类可重写）"""
        pass

    def _execute_action(self, task: PriorityTask, observation: Any) -> Any:
        """
        执行具体动作（子类必须实现）

        Args:
            task: 任务
            observation: 当前观测

        Returns:
            执行结果
        """
        raise NotImplementedError

    def _reflect(self, task: PriorityTask, result: Any) -> None:
        """
        反思机制（子类可重写）

        Args:
            task: 已执行的任务
            result: 执行结果
        """
        verdict = ReflectionVerdict.PROCEED if task.status == AgentTaskStatus.SUCCESS else ReflectionVerdict.RETRY
        trace = ReflectionTrace(
            step=self._total_tasks,
            action=task.action,
            expected="success",
            actual=str(result)[:100],
            verdict=verdict,
            correction="",
        )
        self.add_reflection(trace)
