# -*- coding: utf-8 -*-
"""
Agent 间通讯消息协议（P2 修复 2026-08-30）

定义天道系统中多个 AI Agent 实例之间互相通讯的消息格式、类型、优先级和序列化协议。
参考视频"AI建联"中的两个 AI 互相通讯场景，以及 inter_system_communication 的能力声明机制。

核心概念：
1. AgentMessage：Agent 间通讯的基本消息单元
2. AgentMessageType：消息类型（任务请求/信息共享/提问/响应/心跳/发现）
3. AgentMessagePriority：消息优先级
4. AgentEndpoint：Agent 通讯端点标识
5. 消息序列化：JSON 格式，支持网络传输

消息格式（JSON）：
{
    "message_id": "uuid-v4",
    "from": "agent-id-1",
    "to": "agent-id-2 或 broadcast",
    "type": "task_request | info_share | question | response | heartbeat | discovery",
    "priority": "low | normal | high | critical",
    "content": "消息内容（自然语言或结构化JSON）",
    "capabilities": {"d_model": 256, "devices": ["gpu"], "cpu_cores": 14},
    "timestamp": 1234567890.123,
    "reply_to": "原消息ID（响应消息必填）",
    "ttl": 300,
    "metadata": {}
}
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class AgentMessageType(Enum):
    """Agent 间消息类型"""
    TASK_REQUEST = "task_request"      # 任务请求：请求对方执行任务
    INFO_SHARE = "info_share"          # 信息共享：分享知识/数据/状态
    QUESTION = "question"              # 提问：向对方询问信息
    RESPONSE = "response"              # 响应：回复对方的请求/提问
    HEARTBEAT = "heartbeat"            # 心跳：存活检测和能力更新
    DISCOVERY = "discovery"            # 发现：请求/响应能力声明
    NEGOTIATION = "negotiation"        # 协商：任务分配/资源协商
    CONSENSUS = "consensus"            # 共识：多 Agent 决策共识


class AgentMessagePriority(Enum):
    """Agent 间消息优先级"""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class AgentEndpoint:
    """Agent 通讯端点标识

    唯一标识一个可通讯的 Agent 实例。
    """
    agent_id: str                              # Agent 唯一ID（UUID或实例名）
    agent_name: str = ""                       # Agent 可读名称
    instance_id: str = ""                      # 系统间通讯的实例ID
    endpoint_type: str = "tiandao_agent"      # 端点类型
    capabilities: Dict[str, Any] = field(default_factory=dict)  # 能力声明
    last_seen: float = 0.0                     # 最后心跳时间

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "instance_id": self.instance_id,
            "endpoint_type": self.endpoint_type,
            "capabilities": self.capabilities,
            "last_seen": self.last_seen,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentEndpoint":
        return cls(
            agent_id=data.get("agent_id", ""),
            agent_name=data.get("agent_name", ""),
            instance_id=data.get("instance_id", ""),
            endpoint_type=data.get("endpoint_type", "tiandao_agent"),
            capabilities=data.get("capabilities", {}),
            last_seen=data.get("last_seen", 0.0),
        )

    def is_alive(self, timeout: float = 60.0) -> bool:
        """检查端点是否存活（最后心跳在 timeout 秒内）"""
        if self.last_seen == 0.0:
            return False
        return (time.time() - self.last_seen) < timeout


@dataclass
class AgentMessage:
    """Agent 间通讯消息

    天道系统中多个 AI Agent 实例之间互相通讯的基本消息单元。
    支持 JSON 序列化，可通过 UDP/HTTP/WebSocket 等网络层传输。

    用法:
        msg = AgentMessage(
            from_agent="agent-1",
            to_agent="agent-2",
            msg_type=AgentMessageType.QUESTION,
            content="你能帮我处理这个任务吗？",
        )
        json_str = msg.serialize()
        received = AgentMessage.deserialize(json_str)
    """
    from_agent: str                                    # 发送方 Agent ID
    to_agent: str                                      # 接收方 Agent ID（"broadcast" 为广播）
    msg_type: AgentMessageType                         # 消息类型
    content: str = ""                                  # 消息内容（自然语言或JSON字符串）
    priority: AgentMessagePriority = AgentMessagePriority.NORMAL
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    reply_to: Optional[str] = None                     # 回复的原消息ID
    ttl: int = 300                                     # 消息存活时间（秒）
    capabilities: Dict[str, Any] = field(default_factory=dict)  # 发送方能力声明
    metadata: Dict[str, Any] = field(default_factory=dict)      # 扩展元数据

    def __post_init__(self):
        if isinstance(self.msg_type, str):
            self.msg_type = AgentMessageType(self.msg_type)
        if isinstance(self.priority, str):
            self.priority = AgentMessagePriority(self.priority)

    def serialize(self) -> str:
        """序列化为 JSON 字符串（用于网络传输）"""
        data = {
            "message_id": self.message_id,
            "from": self.from_agent,
            "to": self.to_agent,
            "type": self.msg_type.value,
            "priority": self.priority.value,
            "content": self.content,
            "timestamp": self.timestamp,
            "reply_to": self.reply_to,
            "ttl": self.ttl,
            "capabilities": self.capabilities,
            "metadata": self.metadata,
        }
        return json.dumps(data, ensure_ascii=False)

    @classmethod
    def deserialize(cls, json_str: str) -> "AgentMessage":
        """从 JSON 字符串反序列化"""
        data = json.loads(json_str)
        return cls(
            from_agent=data.get("from", ""),
            to_agent=data.get("to", ""),
            msg_type=AgentMessageType(data.get("type", "info_share")),
            content=data.get("content", ""),
            priority=AgentMessagePriority(data.get("priority", "normal")),
            message_id=data.get("message_id", str(uuid.uuid4())),
            timestamp=data.get("timestamp", time.time()),
            reply_to=data.get("reply_to"),
            ttl=data.get("ttl", 300),
            capabilities=data.get("capabilities", {}),
            metadata=data.get("metadata", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "message_id": self.message_id,
            "from": self.from_agent,
            "to": self.to_agent,
            "type": self.msg_type.value,
            "priority": self.priority.value,
            "content": self.content,
            "timestamp": self.timestamp,
            "reply_to": self.reply_to,
            "ttl": self.ttl,
            "capabilities": self.capabilities,
            "metadata": self.metadata,
        }

    def is_expired(self) -> bool:
        """检查消息是否已过期"""
        return (time.time() - self.timestamp) > self.ttl

    def is_broadcast(self) -> bool:
        """是否为广播消息"""
        return self.to_agent.lower() == "broadcast"

    def create_response(self, content: str,
                        priority: AgentMessagePriority = AgentMessagePriority.NORMAL
                        ) -> "AgentMessage":
        """创建对当前消息的响应消息

        Args:
            content: 响应内容
            priority: 响应优先级

        Returns:
            AgentMessage: 响应消息（reply_to 指向原消息）
        """
        return AgentMessage(
            from_agent=self.to_agent,
            to_agent=self.from_agent,
            msg_type=AgentMessageType.RESPONSE,
            content=content,
            priority=priority,
            reply_to=self.message_id,
        )

    def create_heartbeat(self, capabilities: Dict[str, Any] = None) -> "AgentMessage":
        """创建心跳消息

        Args:
            capabilities: 能力声明（可选，不传则使用当前消息的能力）

        Returns:
            AgentMessage: 心跳消息
        """
        return AgentMessage(
            from_agent=self.from_agent,
            to_agent="broadcast",
            msg_type=AgentMessageType.HEARTBEAT,
            content="heartbeat",
            priority=AgentMessagePriority.LOW,
            capabilities=capabilities or self.capabilities,
            ttl=60,
        )


@dataclass
class AgentMessageQueue:
    """Agent 消息队列（内存内，用于单进程内多 Agent 通讯）

    注意：这是内存内队列，跨进程通讯请使用 inter_system_communication 的网络层。
    """
    max_size: int = 1000
    _messages: List[AgentMessage] = field(default_factory=list)

    def push(self, message: AgentMessage) -> bool:
        """推入消息，队列满时丢弃最旧的消息"""
        if len(self._messages) >= self.max_size:
            self._messages.pop(0)
        self._messages.append(message)
        return True

    def pop(self) -> Optional[AgentMessage]:
        """弹出最早的消息"""
        if not self._messages:
            return None
        return self._messages.pop(0)

    def peek(self) -> Optional[AgentMessage]:
        """查看最早的消息但不弹出"""
        if not self._messages:
            return None
        return self._messages[0]

    def get_for_agent(self, agent_id: str) -> List[AgentMessage]:
        """获取指定 Agent 的所有未过期消息（不弹出）"""
        return [
            m for m in self._messages
            if (m.to_agent == agent_id or m.is_broadcast())
            and not m.is_expired()
        ]

    def pop_for_agent(self, agent_id: str) -> List[AgentMessage]:
        """弹出指定 Agent 的所有未过期消息"""
        result = []
        remaining = []
        for m in self._messages:
            if (m.to_agent == agent_id or m.is_broadcast()) and not m.is_expired():
                result.append(m)
            else:
                remaining.append(m)
        self._messages = remaining
        return result

    def clear_expired(self) -> int:
        """清理过期消息，返回清理数量"""
        before = len(self._messages)
        self._messages = [m for m in self._messages if not m.is_expired()]
        return before - len(self._messages)

    def __len__(self) -> int:
        return len(self._messages)


__all__ = [
    "AgentMessageType",
    "AgentMessagePriority",
    "AgentEndpoint",
    "AgentMessage",
    "AgentMessageQueue",
]
