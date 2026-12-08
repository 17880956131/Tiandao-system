# -*- coding: utf-8 -*-
"""
圆桌会议网络适配器（P0 修复 2026-08-30）

桥接圆桌会议（RoundTableSpace，内存内多系统共识）和系统间通讯网络
（AgentCommunicationAdapter + inter_system_communication），
让圆桌会议的消息可以通过网络传输到其他天道实例，实现真正的"两个AI互相通讯"。

解决问题：之前 round_table 是内存内的多系统共识，无法跨进程/跨机器通讯。
本适配器让圆桌会议的消息同时在内存内分发和网络传输，实现多实例协同。

架构：
    本地 Agent → publish/request → RoundTableSpace（内存内分发）
                              ↓ 同时
                         NetworkRoundTableAdapter
                              ↓ 转换为 AgentMessage
                    AgentCommunicationAdapter（网络传输）
                              ↓
                    远程实例的 NetworkRoundTableAdapter
                              ↓ 注入
                    远程 RoundTableSpace（内存内分发）

用法:

    from common.L5_2_services.round_table.network_adapter import NetworkRoundTableAdapter
    from common.L5_2_services.round_table.space import RoundTableSpace

    # 1. 获取圆桌会议单例
    space = RoundTableSpace()

    # 2. 创建网络适配器并启动
    adapter = NetworkRoundTableAdapter(
        space=space,
        agent_id="instance-1",
        agent_name="天道实例1",
    )
    adapter.start()

    # 3. 注册席位（本地+网络广播）
    adapter.register_seat("cognitive-agent", seat_id=1)

    # 4. 发布消息（本地分发+网络广播）
    adapter.publish_message(
        from_system="cognitive-agent",
        topic="task_discussion",
        content="我们来讨论这个任务",
    )

    # 5. 停止
    adapter.stop()
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.types.agent.communication import (
    AgentMessage,
    AgentMessagePriority,
    AgentMessageType,
)

logger = logging.getLogger(__name__)


class NetworkRoundTableAdapter:
    """圆桌会议网络适配器

    桥接圆桌会议（内存内）和系统间通讯网络，实现多实例协同。
    消息同时在本地圆桌会议分发和通过网络广播到其他实例。
    """

    def __init__(self,
                 space: Any,
                 agent_id: str,
                 agent_name: str = "",
                 capabilities: Dict[str, Any] = None,
                 enable_udp: bool = True,
                 udp_port: int = 50000,
                 network_topic_prefix: str = "round_table:",
                 on_remote_message: Callable[[AgentMessage], None] = None):
        """初始化网络适配器

        Args:
            space: RoundTableSpace 单例实例
            agent_id: 本实例的 Agent ID（网络通讯标识）
            agent_name: 本实例的可读名称
            capabilities: 能力声明
            enable_udp: 是否启用 UDP 广播
            udp_port: UDP 端口
            network_topic_prefix: 网络消息的 topic 前缀（用于区分圆桌消息）
            on_remote_message: 收到远程消息时的回调
        """
        self.space = space
        self.agent_id = agent_id
        self.agent_name = agent_name or agent_id
        self.capabilities = capabilities or {}
        self.enable_udp = enable_udp
        self.udp_port = udp_port
        self.network_topic_prefix = network_topic_prefix
        self.on_remote_message = on_remote_message

        # 内部状态
        self._running = False
        self._comm_adapter: Optional[Any] = None
        self._receive_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._local_seats: Dict[str, int] = {}  # 本地注册的席位
        self._lock = threading.Lock()

        # 统计
        self._stats = {
            "local_messages": 0,
            "network_messages_sent": 0,
            "network_messages_received": 0,
            "remote_seats_discovered": 0,
        }

    def start(self) -> bool:
        """启动网络适配器

        1. 创建 AgentCommunicationAdapter 并连接
        2. 启动消息接收线程
        3. 广播本实例的席位信息

        Returns:
            bool: 启动成功返回 True
        """
        if self._running:
            logger.warning("[圆桌网络] 适配器已在运行")
            return True

        try:
            from common.L3_0_base.inter_system_communication.agent_communication import (
                AgentCommunicationAdapter,
            )

            # 1. 创建通讯适配器
            self._comm_adapter = AgentCommunicationAdapter(
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                capabilities=self.capabilities,
                enable_udp=self.enable_udp,
                udp_port=self.udp_port,
                message_callback=self._on_network_message,
            )
            self._comm_adapter.connect()

            # 2. 启动接收线程
            self._stop_event.clear()
            self._receive_thread = threading.Thread(
                target=self._receive_loop,
                daemon=True,
                name=f"round-table-net-{self.agent_id}",
            )
            self._receive_thread.start()

            self._running = True
            logger.info("[圆桌网络] 适配器已启动 (agent_id=%s, udp=%s)",
                        self.agent_id, self.enable_udp)
            return True

        except Exception as e:
            logger.error("[圆桌网络] 启动失败: %s", e)
            return False

    def stop(self) -> None:
        """停止网络适配器"""
        if not self._running:
            return

        self._stop_event.set()
        if self._receive_thread and self._receive_thread.is_alive():
            self._receive_thread.join(timeout=5)

        if self._comm_adapter:
            try:
                self._comm_adapter.disconnect()
            except Exception as e:
                logger.debug("stop 操作失败: %s", e)

        self._running = False
        logger.info("[圆桌网络] 适配器已停止")

    def register_seat(self, system_name: str, seat_id: Optional[int] = None,
                      broadcast: bool = True) -> bool:
        """注册席位（本地+可选网络广播）

        Args:
            system_name: 系统名称
            seat_id: 席位ID（可选）
            broadcast: 是否广播到网络

        Returns:
            bool: 注册成功返回 True
        """
        try:
            # 本地注册
            self.space.register_seat(system_name, seat_id=seat_id)
            with self._lock:
                self._local_seats[system_name] = seat_id or 0

            # 网络广播
            if broadcast and self._running and self._comm_adapter:
                msg = AgentMessage(
                    from_agent=self.agent_id,
                    to_agent="broadcast",
                    msg_type=AgentMessageType.DISCOVERY,
                    content=json.dumps({
                        "action": "register_seat",
                        "system_name": system_name,
                        "seat_id": seat_id,
                        "instance": self.agent_name,
                    }, ensure_ascii=False),
                    priority=AgentMessagePriority.NORMAL,
                )
                self._comm_adapter.send_message(msg)
                self._stats["network_messages_sent"] += 1

            return True
        except Exception as e:
            logger.error("[圆桌网络] 注册席位失败: %s", e)
            return False

    def publish_message(self, from_system: str, topic: str, content: str,
                        priority: str = "normal", broadcast: bool = True) -> Optional[Any]:
        """发布消息（本地分发+可选网络广播）

        Args:
            from_system: 发送方系统名称
            topic: 议题
            content: 消息内容
            priority: 优先级
            broadcast: 是否广播到网络

        Returns:
            RoundTableMessage 或 None
        """
        try:
            from common.L1_0_definitions.types.round_table.message_types import (
                MessagePriority, RoundTableMessage,
            )

            # 本地发布
            # 安全转换 priority（字符串→MessagePriority IntEnum）
            rt_priority = self._convert_priority(priority, target="round_table")
            msg = RoundTableMessage(
                from_system=from_system,
                topic=topic,
                content=content,
                priority=rt_priority,
            )
            result = self.space.publish(msg)
            self._stats["local_messages"] += 1

            # 网络广播
            if broadcast and self._running and self._comm_adapter:
                net_msg = AgentMessage(
                    from_agent=f"{self.agent_id}:{from_system}",
                    to_agent="broadcast",
                    msg_type=AgentMessageType.INFO_SHARE,
                    content=json.dumps({
                        "topic": f"{self.network_topic_prefix}{topic}",
                        "from_system": from_system,
                        "content": content,
                        "instance": self.agent_name,
                    }, ensure_ascii=False),
                    priority=self._convert_priority(priority, target="agent"),
                )
                self._comm_adapter.send_message(net_msg)
                self._stats["network_messages_sent"] += 1

            return result
        except Exception as e:
            logger.error("[圆桌网络] 发布消息失败: %s", e)
            return None

    def request_message(self, from_system: str, to_systems: List[str],
                        topic: str, content: str, broadcast: bool = True) -> Optional[Any]:
        """发送请求消息（本地+可选网络）

        Args:
            from_system: 发送方
            to_systems: 目标系统列表
            topic: 议题
            content: 内容
            broadcast: 是否网络广播

        Returns:
            RoundTableMessage 或 None
        """
        try:
            from common.L1_0_definitions.types.round_table.message_types import RoundTableMessage

            msg = RoundTableMessage(
                from_system=from_system,
                topic=topic,
                content=content,
                to_systems=to_systems,
            )
            result = self.space.request(msg)
            self._stats["local_messages"] += 1

            if broadcast and self._running and self._comm_adapter:
                net_msg = AgentMessage(
                    from_agent=f"{self.agent_id}:{from_system}",
                    to_agent="broadcast",
                    msg_type=AgentMessageType.TASK_REQUEST,
                    content=json.dumps({
                        "topic": f"{self.network_topic_prefix}{topic}",
                        "from_system": from_system,
                        "to_systems": to_systems,
                        "content": content,
                        "instance": self.agent_name,
                    }, ensure_ascii=False),
                )
                self._comm_adapter.send_message(net_msg)
                self._stats["network_messages_sent"] += 1

            return result
        except Exception as e:
            logger.error("[圆桌网络] 请求消息失败: %s", e)
            return None

    def discover_remote_peers(self) -> List[Dict[str, Any]]:
        """发现远程对等体

        Returns:
            远程对等体信息列表
        """
        if not self._running or not self._comm_adapter:
            return []
        peers = self._comm_adapter.discover_peers()
        self._stats["remote_seats_discovered"] = len(peers)
        return [p.to_dict() for p in peers]

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "running": self._running,
            "agent_id": self.agent_id,
            "local_seats": len(self._local_seats),
            **self._stats,
        }

    def _receive_loop(self) -> None:
        """消息接收循环（后台线程）"""
        while not self._stop_event.is_set():
            try:
                if self._comm_adapter:
                    messages = self._comm_adapter.receive_messages(limit=50)
                    for msg in messages:
                        self._handle_remote_message(msg)
            except Exception as e:
                logger.debug("[圆桌网络] 接收循环异常: %s", e)
            self._stop_event.wait(0.5)

    def _handle_remote_message(self, msg: AgentMessage) -> None:
        """处理远程消息

        将网络消息转换为圆桌会议消息并注入本地圆桌空间。
        """
        try:
            # 忽略自己发送的消息
            if msg.from_agent.startswith(self.agent_id):
                return

            self._stats["network_messages_received"] += 1

            # 解析消息内容
            try:
                data = json.loads(msg.content)
            except (json.JSONDecodeError, TypeError):
                data = {"content": msg.content}

            # 处理席位注册
            if msg.msg_type == AgentMessageType.DISCOVERY:
                action = data.get("action")
                if action == "register_seat":
                    system_name = data.get("system_name", "")
                    remote_seat_id = data.get("seat_id")
                    if system_name and system_name not in self._local_seats:
                        # 远程席位注册到本地圆桌（标记为远程）
                        try:
                            self.space.register_seat(
                                system_name,
                                seat_id=remote_seat_id,
                            )
                            logger.info("[圆桌网络] 远程席位注册: %s (来自 %s)",
                                        system_name, msg.from_agent)
                        except Exception as e:
                            logger.debug("_handle_remote_message 操作失败: %s", e)

            # 处理普通消息：注入本地圆桌
            elif msg.msg_type in (AgentMessageType.INFO_SHARE, AgentMessageType.TASK_REQUEST):
                topic = data.get("topic", "").replace(self.network_topic_prefix, "")
                from_system = data.get("from_system", msg.from_agent)
                content = data.get("content", msg.content)

                if topic and from_system:
                    try:
                        from common.L1_0_definitions.types.round_table.message_types import (
                            RoundTableMessage,
                        )
                        rt_msg = RoundTableMessage(
                            from_system=from_system,
                            topic=topic,
                            content=content,
                        )
                        # 标记为远程消息（通过 metadata）
                        rt_msg.metadata = getattr(rt_msg, 'metadata', {})
                        rt_msg.metadata["remote_source"] = msg.from_agent
                        self.space.publish(rt_msg)
                        logger.debug("[圆桌网络] 远程消息注入: %s → %s",
                                     from_system, topic)
                    except Exception as e:
                        logger.debug("[圆桌网络] 远程消息注入失败: %s", e)

            # 触发用户回调
            if self.on_remote_message:
                try:
                    self.on_remote_message(msg)
                except Exception as e:
                    logger.debug("_handle_remote_message 操作失败: %s", e)

        except Exception as e:
            logger.debug("[圆桌网络] 处理远程消息异常: %s", e)

    def _on_network_message(self, msg: AgentMessage) -> None:
        """网络消息回调（由 AgentCommunicationAdapter 调用）"""
        pass  # 消息在 _receive_loop 中统一处理

    @staticmethod
    def _convert_priority(priority: Any, target: str = "round_table") -> Any:
        """安全转换优先级（字符串→枚举）

        Args:
            priority: 优先级（字符串/枚举/整数）
            target: 目标类型 "round_table" 或 "agent"

        Returns:
            对应的枚举值
        """
        if target == "round_table":
            from common.L1_0_definitions.types.round_table.message_types import MessagePriority
            if isinstance(priority, MessagePriority):
                return priority
            if isinstance(priority, int):
                try:
                    return MessagePriority(priority)
                except ValueError:
                    return MessagePriority.NORMAL
            if isinstance(priority, str):
                mapping = {
                    "urgent": MessagePriority.URGENT,
                    "high": MessagePriority.HIGH,
                    "normal": MessagePriority.NORMAL,
                    "low": MessagePriority.LOW,
                    "background": MessagePriority.BACKGROUND,
                }
                return mapping.get(priority.lower(), MessagePriority.NORMAL)
            return MessagePriority.NORMAL
        else:  # agent
            if isinstance(priority, AgentMessagePriority):
                return priority
            if isinstance(priority, str):
                mapping = {
                    "low": AgentMessagePriority.LOW,
                    "normal": AgentMessagePriority.NORMAL,
                    "high": AgentMessagePriority.HIGH,
                    "critical": AgentMessagePriority.CRITICAL,
                }
                return mapping.get(priority.lower(), AgentMessagePriority.NORMAL)
            return AgentMessagePriority.NORMAL

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False


__all__ = ["NetworkRoundTableAdapter"]
