# -*- coding: utf-8 -*-
"""
圆桌席位 — 每个 C4 系统在圆桌上的位置

每个席位有独立的输入队列（收到的消息）和订阅列表（关注哪些议题）。
"""


from __future__ import annotations

import logging
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Set

from common.L1_0_definitions.types.round_table.message_types import (
    RoundTableMessage,
    ConsensusState
)
from common.L1_0_definitions.types.system.round_table_types import SeatStatus

logger = logging.getLogger(__name__)


class Seat:
    """圆桌席位 — 代表一个 C4 系统在圆桌上的位置

    每个席位维护:
    - 输入队列：收到的消息
    - 订阅列表：关注哪些议题
    - 回调函数：收到消息时的处理逻辑

    用法:
        seat = Seat("tianwang", seat_id=1)
        seat.subscribe("perception.*")
        seat.set_handler(lambda msg: print(msg.topic))
        seat.activate()
    """

    def __init__(
        self,
        system_name: str,
        seat_id: int = 0,
        domain: str = "",
    ):
        self.system_name: str = system_name
        self.seat_id: int = seat_id
        self.domain: str = domain  # 主要议题领域
        self.status: SeatStatus = SeatStatus.INACTIVE

        # 输入队列：待处理的消息
        self._inbox: Deque[RoundTableMessage] = deque(maxlen=1000)

        # 订阅列表：关注的议题模式（支持通配符 *）
        self._subscriptions: Set[str] = set()

        # 消息处理器
        self._handler: Optional[Callable[[RoundTableMessage], Any]] = None

        # 响应处理器（用于请求-响应模式）
        self._response_handler: Optional[Callable[[RoundTableMessage], Any]] = None

        # 统计
        self._stats: Dict[str, int] = {
            "received": 0,
            "processed": 0,
            "published": 0,
            "errors": 0,
        }

    # ── 生命周期 ──────────────────────────────────────────

    def activate(self) -> None:
        """激活席位"""
        self.status = SeatStatus.ACTIVE
        logger.info(f"[圆桌] 席位 {self.system_name}(#{self.seat_id}) 已激活")

    def suspend(self) -> None:
        """挂起席位"""
        self.status = SeatStatus.SUSPENDED
        logger.info(f"[圆桌] 席位 {self.system_name}(#{self.seat_id}) 已挂起")

    @property
    def is_active(self) -> bool:
        return self.status == SeatStatus.ACTIVE

    # ── 订阅管理 ──────────────────────────────────────────

    def subscribe(self, topic_pattern: str) -> None:
        """订阅议题模式（支持通配符 *）

        示例:
            seat.subscribe("perception.*")       # 订阅所有感知议题
            seat.subscribe("security.alert.*")    # 订阅安全告警
            seat.subscribe("knowledge.update")    # 订阅知识更新
        """
        self._subscriptions.add(topic_pattern)

    def unsubscribe(self, topic_pattern: str) -> None:
        """取消订阅"""
        self._subscriptions.discard(topic_pattern)

    def is_subscribed(self, topic: str) -> bool:
        """检查是否订阅了某议题"""
        for pattern in self._subscriptions:
            if self._match_topic(pattern, topic):
                return True
        return False

    @staticmethod
    def _match_topic(pattern: str, topic: str) -> bool:
        """通配符匹配

        "perception.*" 匹配 "perception.new_visual_data"
        "security.*" 匹配 "security.alert.intrusion"
        "*" 匹配所有
        """
        if pattern == "*":
            return True
        if "*" not in pattern:
            return pattern == topic
        # 通配符匹配
        prefix = pattern.split("*")[0]
        return topic.startswith(prefix)

    # ── 消息处理 ──────────────────────────────────────────

    def receive(self, message: RoundTableMessage) -> bool:
        """接收一条消息到输入队列

        Returns:
            True 如果消息被接收（席位活跃且订阅了该议题）
        """
        if not self.is_active:
            return False
        if not self.is_subscribed(message.topic) and not message.is_broadcast:
            # 非广播消息且未订阅，检查是否是直接目标
            if message.to_systems and self.system_name not in message.to_systems:
                return False
        self._inbox.append(message)
        self._stats["received"] += 1
        return True

    def process_next(self) -> Optional[RoundTableMessage]:
        """处理下一条消息

        如果设置了处理器，会调用处理器处理消息。
        返回被处理的消息，如果没有消息则返回 None。
        """
        if not self._inbox:
            return None
        message = self._inbox.popleft()
        if self._handler:
            try:
                self._handler(message)
                self._stats["processed"] += 1
            except Exception as e:
                logger.error(f"[圆桌] {self.system_name} 处理消息失败: {e}")
                self._stats["errors"] += 1
        else:
            self._stats["processed"] += 1
        return message

    def process_all(self) -> int:
        """处理所有待处理消息，返回处理数量"""
        count = 0
        while self._inbox:
            self.process_next()
            count += 1
        return count

    # ── 回调设置 ──────────────────────────────────────────

    def set_handler(self, handler: Callable[[RoundTableMessage], Any]) -> None:
        """设置消息处理器"""
        self._handler = handler

    def set_response_handler(self, handler: Callable[[RoundTableMessage], Any]) -> None:
        """设置响应处理器（用于请求-响应模式）"""
        self._response_handler = handler

    def respond(self, message: RoundTableMessage, data: Any) -> None:
        """对一条消息添加响应"""
        message.add_response(self.system_name, data)
        if self._response_handler:
            self._response_handler(message)

    # ── 状态查询 ──────────────────────────────────────────

    @property
    def pending_count(self) -> int:
        """待处理消息数"""
        return len(self._inbox)

    @property
    def stats(self) -> Dict[str, int]:
        """获取统计信息"""
        return dict(self._stats)

    def __repr__(self) -> str:
        return (
            f"Seat({self.system_name}, #{self.seat_id}, "
            f"{self.status.value}, pending={self.pending_count})"
        )
