# -*- coding: utf-8 -*-
"""圆桌协议消息定义 — L1 定义层版本

议题是系统间通讯的基本单位，含类型、数据、发起者、优先级。
"""
from __future__ import annotations

import enum
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class MessagePriority(enum.IntEnum):
    """议题优先级：0=紧急 ~ 5=低优先级"""
    URGENT = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BACKGROUND = 4


class ConsensusState(enum.Enum):
    """共识状态"""
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    TIMEOUT = "timeout"
    INDIVIDUAL = "individual"


@dataclass
class RoundTableMessage:
    """圆桌消息 — 系统间通讯的基本单位"""
    topic: str
    from_system: str
    payload: Dict[str, Any] = field(default_factory=dict)
    to_systems: Optional[List[str]] = None
    priority: MessagePriority = MessagePriority.NORMAL
    message_id: str = field(default_factory=lambda: f"rt-{uuid.uuid4().hex[:12]}")
    round: int = 0
    timestamp: float = field(default_factory=time.time)
    ttl_rounds: int = 10
    consensus: ConsensusState = ConsensusState.PENDING
    responses: Dict[str, Any] = field(default_factory=dict)
    _event: Optional[Any] = field(default=None, repr=False)
    source: 'Any' = None

    @property
    def is_broadcast(self) -> bool:
        """是否为广播消息"""
        return self.to_systems is None or len(self.to_systems) == 0

    @property
    def is_expired(self) -> bool:
        """消息是否过期"""
        return self.ttl_rounds <= 0

    def decrement_ttl(self) -> None:
        """递减存活轮次"""
        self.ttl_rounds -= 1

    def add_response(self, system_name: str, data: Any) -> None:
        """添加一个系统的响应"""
        self.responses[system_name] = data

    def has_response_from(self, system_name: str) -> bool:
        """是否已收到某系统的响应"""
        return system_name in self.responses

    @property
    def response_count(self) -> int:
        """已收到响应数"""
        return len(self.responses)

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典"""
        return {
            "message_id": self.message_id,
            "topic": self.topic,
            "from": self.from_system,
            "to": self.to_systems,
            "priority": int(self.priority),
            "round": self.round,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "ttl_rounds": self.ttl_rounds,
            "consensus": self.consensus.value,
            "responses": dict(self.responses),
        }


__all__ = ["MessagePriority", "ConsensusState", "RoundTableMessage"]
