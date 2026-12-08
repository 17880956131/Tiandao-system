# -*- coding: utf-8 -*-
"""
Agent 通讯接入层（P1 修复 2026-08-30）

封装 inter_system_communication 的服务发现/能力声明/UDP发现，
为 AI Agent 提供统一的通讯接口：connect/send_message/receive_message/discover_peers。

解决问题：之前 inter_system_communication 只有基础设施，没有 Agent 层使用它。
本类是 Agent 与通讯基础设施之间的桥梁，让任何 Agent 都能轻松接入系统间通讯网络。

架构：
    Agent（业务逻辑）
       ↓ 使用
    AgentCommunicationAdapter（本类，接入层）
       ↓ 封装
    ServiceDiscovery + UDPDiscovery + CapabilityDeclaration（基础设施）
       ↓ 传输
    UDP广播 / HTTP / 内存内队列

用法:
    from common.L3_0_base.inter_system_communication.agent_communication import AgentCommunicationAdapter
    from common.L1_0_definitions.types.agent.communication import AgentMessage, AgentMessageType

    # 1. 创建并连接
    adapter = AgentCommunicationAdapter(agent_id="agent-1", agent_name="测试Agent")
    adapter.connect()

    # 2. 发现其他 Agent
    peers = adapter.discover_peers()
    print(f"发现 {len(peers)} 个其他 Agent")

    # 3. 发送消息
    msg = AgentMessage(
        from_agent="agent-1",
        to_agent="agent-2",
        msg_type=AgentMessageType.QUESTION,
        content="你能帮我处理这个任务吗？",
    )
    adapter.send_message(msg)

    # 4. 接收消息
    messages = adapter.receive_messages()
    for msg in messages:
        print(f"收到来自 {msg.from_agent} 的消息: {msg.content}")
        response = msg.create_response("当然可以！")
        adapter.send_message(response)

    # 5. 断开
    adapter.disconnect()
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.types.agent.communication import (
    AgentEndpoint,
    AgentMessage,
    AgentMessagePriority,
    AgentMessageQueue,
    AgentMessageType,
)

logger = logging.getLogger(__name__)


class AgentCommunicationAdapter:
    """Agent 通讯接入层

    封装系统间通讯基础设施，为 AI Agent 提供统一的通讯接口。
    支持网络传输（UDP广播发现）和内存内队列（单进程内多 Agent）两种模式。

    L8 降级：网络不可用时自动降级为内存内队列模式，不影响 Agent 正常运行。
    """

    def __init__(self,
                 agent_id: str,
                 agent_name: str = "",
                 capabilities: Dict[str, Any] = None,
                 enable_udp: bool = True,
                 udp_port: int = 50000,
                 heartbeat_interval: float = 10.0,
                 message_callback: Callable[[AgentMessage], None] = None):
        """初始化 Agent 通讯接入层

        Args:
            agent_id: Agent 唯一 ID
            agent_name: Agent 可读名称
            capabilities: 能力声明（d_model/devices/cpu_cores 等）
            enable_udp: 是否启用 UDP 广播发现（跨进程通讯）
            udp_port: UDP 广播端口
            heartbeat_interval: 心跳间隔（秒）
            message_callback: 收到消息时的回调函数（可选）
        """
        self.agent_id = agent_id
        self.agent_name = agent_name or agent_id
        self.capabilities = capabilities or {}
        self.enable_udp = enable_udp
        self.udp_port = udp_port
        self.heartbeat_interval = heartbeat_interval
        self.message_callback = message_callback

        # 内部状态
        self._connected = False
        self._service_discovery = None
        self._udp_discovery = None
        self._capability_decl = None
        self._message_queue = AgentMessageQueue(max_size=2000)
        self._peers: Dict[str, AgentEndpoint] = {}
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._stop_heartbeat = threading.Event()
        self._lock = threading.Lock()

        # 端点信息
        self._endpoint = AgentEndpoint(
            agent_id=agent_id,
            agent_name=agent_name,
            capabilities=capabilities or {},
            last_seen=time.time(),
        )

    def connect(self) -> bool:
        """连接到系统间通讯网络

        1. 初始化能力声明
        2. 启动服务发现（本地注册表）
        3. 启动 UDP 广播发现（跨进程）
        4. 启动心跳线程

        Returns:
            bool: 连接成功返回 True，失败返回 False（L8 降级为内存内模式）
        """
        if self._connected:
            logger.warning("[AgentComm] %s 已连接，忽略重复 connect", self.agent_id)
            return True

        try:
            from common.L3_0_base.inter_system_communication import (
                CapabilityDeclaration,
                ServiceDiscovery,
                ServiceRegistry,
            )

            # 1. 初始化能力声明
            self._capability_decl = CapabilityDeclaration(
                instance_name=self.agent_name
            )
            capability = self._capability_decl.initialize_from_osal()
            # 用传入的 capabilities 增强
            for k, v in self.capabilities.items():
                if hasattr(capability, k):
                    setattr(capability, k, v)
            self._endpoint.capabilities = capability.to_dict() if hasattr(capability, 'to_dict') else self.capabilities
            self._endpoint.instance_id = getattr(capability, 'instance_id', '')

            # 2. 启动服务发现
            registry = ServiceRegistry()
            self._service_discovery = ServiceDiscovery(capability, registry)
            self._service_discovery.start(heartbeat_interval=self.heartbeat_interval)

            # 3. 启动 UDP 广播发现（跨进程）
            if self.enable_udp:
                try:
                    from common.L3_0_base.inter_system_communication.udp_discovery import UDPDiscovery
                    self._udp_discovery = UDPDiscovery(
                        port=self.udp_port,
                        broadcast_interval=self.heartbeat_interval,
                        timeout=30,
                    )
                    self._udp_discovery.start(capability)
                    logger.info("[AgentComm] %s UDP 广播发现已启动 (port=%d)",
                                self.agent_id, self.udp_port)
                except Exception as e:
                    logger.warning("[AgentComm] %s UDP 发现启动失败(降级内存内模式): %s",
                                   self.agent_id, e)

            # 4. 启动心跳线程
            self._stop_heartbeat.clear()
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                daemon=True,
                name=f"agent-comm-heartbeat-{self.agent_id}",
            )
            self._heartbeat_thread.start()

            self._connected = True
            self._endpoint.last_seen = time.time()
            # [2026-10-04] 启动 UDP 消息监听线程（接收广播发给自己的消息）
            if self.enable_udp:
                self._start_message_listener()
            logger.info("[AgentComm] %s 已连接到系统间通讯网络", self.agent_id)
            return True

        except Exception as e:
            logger.warning("[AgentComm] %s 连接失败(降级为内存内模式): %s", self.agent_id, e)
            # L8 降级：内存内模式仍然可用
            self._connected = True
            self._endpoint.last_seen = time.time()
            return True

    def disconnect(self) -> None:
        """断开通讯网络连接"""
        if not self._connected:
            return

        self._stop_heartbeat.set()
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=5)

        try:
            if self._udp_discovery:
                self._udp_discovery.stop()
        except Exception as e:
            logger.debug("disconnect 操作失败: %s", e)
        try:
            if self._service_discovery:
                self._service_discovery.stop()
        except Exception as e:
            logger.debug("disconnect 操作失败: %s", e)

        self._connected = False
        logger.info("[AgentComm] %s 已断开", self.agent_id)

    def send_message(self, message: AgentMessage) -> bool:
        """发送消息

        Args:
            message: 要发送的 AgentMessage

        Returns:
            bool: 发送成功返回 True
        """
        if not self._connected:
            logger.warning("[AgentComm] %s 未连接，消息发送失败", self.agent_id)
            return False

        # 确保发送方是自己
        if message.from_agent != self.agent_id:
            message.from_agent = self.agent_id

        # 广播消息：存入本地队列（内存内模式）+ UDP 广播（网络模式）
        try:
            with self._lock:
                self._message_queue.push(message)
        except Exception as e:
            logger.debug("send_message 操作失败: %s", e)

        # [2026-10-04] 实现原 TODO 网络传输层：UDP 广播序列化消息到目标 Agent。
        # 目标按 to_agent 过滤（广播给所有监听者，非目标 Agent 丢弃）；L8：网络失败
        # 静默降级为内存内模式，不影响发送方。
        if self.enable_udp:
            self._udp_send_message(message)
        logger.debug("[AgentComm] %s → %s: [%s] %s",
                     message.from_agent, message.to_agent,
                     message.msg_type.value, message.content[:50])
        return True

    def receive_messages(self, limit: int = 100) -> List[AgentMessage]:
        """接收发给自己的消息

        Args:
            limit: 最大返回消息数

        Returns:
            List[AgentMessage]: 未过期的消息列表
        """
        if not self._connected:
            return []

        with self._lock:
            messages = self._message_queue.pop_for_agent(self.agent_id)

        # 触发回调
        if self.message_callback and messages:
            for msg in messages:
                try:
                    self.message_callback(msg)
                except Exception as e:
                    logger.error("[AgentComm] 消息回调异常: %s", e)

        return messages[:limit]

    def discover_peers(self) -> List[AgentEndpoint]:
        """发现其他在线 Agent

        Returns:
            List[AgentEndpoint]: 其他 Agent 端点列表
        """
        peers = []

        # 从服务发现注册表获取
        if self._service_discovery:
            try:
                registry = self._service_discovery.get_registry()
                summary = registry.get_summary()
                instances = summary.get("instances", [])
                for inst in instances:
                    if inst.get("id") != self._endpoint.instance_id:
                        peer = AgentEndpoint(
                            agent_id=inst.get("id", ""),
                            agent_name=inst.get("name", ""),
                            instance_id=inst.get("id", ""),
                            capabilities={
                                "devices": inst.get("devices", []),
                                "d_model": inst.get("d_model", 0),
                                "load": inst.get("load", {}),
                            },
                            last_seen=time.time(),
                        )
                        peers.append(peer)
                        self._peers[peer.agent_id] = peer
            except Exception as e:
                logger.debug("[AgentComm] 服务发现获取失败: %s", e)

        # 从 UDP 发现获取
        if self._udp_discovery:
            try:
                discovered = self._udp_discovery.get_discovered_count()
                logger.debug("[AgentComm] UDP 发现 %d 个实例", discovered)
            except Exception as e:
                logger.debug("discover_peers 操作失败: %s", e)

        return peers

    def send_heartbeat(self) -> None:
        """发送心跳（更新存活状态和能力声明）"""
        self._endpoint.last_seen = time.time()
        if self._service_discovery:
            try:
                # 服务发现内部有心跳机制，这里更新端点状态
                pass
            except Exception as e:
                logger.debug("send_heartbeat 操作失败: %s", e)

    def get_status(self) -> Dict[str, Any]:
        """获取通讯状态

        Returns:
            包含连接状态、在线对等体数、消息队列长度等信息的字典
        """
        return {
            "connected": self._connected,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "peers_count": len(self._peers),
            "message_queue_size": len(self._message_queue),
            "udp_enabled": self._udp_discovery is not None,
            "capabilities": self._endpoint.capabilities,
        }

    def _heartbeat_loop(self) -> None:
        """心跳循环（后台线程）"""
        while not self._stop_heartbeat.is_set():
            try:
                self.send_heartbeat()
                # 清理过期的对等体
                expired = [pid for pid, peer in self._peers.items()
                           if not peer.is_alive(timeout=60)]
                for pid in expired:
                    del self._peers[pid]
                # 清理过期消息
                self._message_queue.clear_expired()
            except Exception as e:
                logger.debug("[AgentComm] 心跳循环异常: %s", e)
            self._stop_heartbeat.wait(self.heartbeat_interval)

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False

    # ── [2026-10-04] 网络传输层（UDP 广播消息通道） ──

    def _udp_send_message(self, message: AgentMessage) -> None:
        """UDP 广播序列化消息到网络（L8：失败静默降级内存内模式）。"""
        try:
            import json
            import socket as _sock
            payload = {
                "kind": "agent_msg",
                "from": self.agent_id,
                "to": message.to_agent,
                "message": message.serialize(),
            }
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            sock = _sock.socket(_sock.AF_INET, _sock.SOCK_DGRAM)
            sock.setsockopt(_sock.SOL_SOCKET, _sock.SO_BROADCAST, 1)
            sock.sendto(data, ("<broadcast>", self.udp_port))
            sock.close()
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("[AgentComm] %s UDP 消息发送失败(降级内存内): %s", self.agent_id, e)

    def _start_message_listener(self) -> None:
        """启动 UDP 消息监听线程（接收广播发给自己的消息）。"""
        try:
            import socket as _sock
            sock = _sock.socket(_sock.AF_INET, _sock.SOCK_DGRAM)
            sock.setsockopt(_sock.SOL_SOCKET, _sock.SO_REUSEADDR, 1)
            try:
                sock.setsockopt(_sock.SOL_SOCKET, _sock.SO_REUSEPORT, 1)
            except (AttributeError, OSError) as e:
                logger.debug("_start_message_listener 操作失败: %s", e)
            sock.bind(("", self.udp_port))
            sock.settimeout(1.0)
            self._listener_sock = sock
            self._listener_thread = threading.Thread(
                target=self._message_listen_loop, daemon=True,
                name=f"agent-comm-listen-{self.agent_id}",
            )
            self._listener_thread.start()
            logger.info("[AgentComm] %s UDP 消息监听已启动 (port=%d)", self.agent_id, self.udp_port)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[AgentComm] %s UDP 消息监听启动失败(仅内存内): %s", self.agent_id, e)

    def _message_listen_loop(self) -> None:
        """UDP 消息监听循环：接收广播 → 解析 → 过滤 → 入队。"""
        import socket as _sock
        sock = getattr(self, "_listener_sock", None)
        if sock is None:
            return
        while not self._stop_heartbeat.is_set():
            try:
                data, addr = sock.recvfrom(65535)
                self._handle_network_message(data, addr)
            except _sock.timeout:
                continue
            except Exception as e:  # noqa: BLE001 — L8
                if self._stop_heartbeat.is_set():
                    break
                logger.debug("[AgentComm] %s 监听循环异常: %s", self.agent_id, e)
        try:
            sock.close()
        except Exception as e:
            logger.debug("_message_listen_loop 操作失败: %s", e)

    def _handle_network_message(self, data: bytes, addr: Any) -> None:
        """处理收到的网络消息：忽略自己发的，只收发给自己的。"""
        import json
        try:
            obj = json.loads(data.decode("utf-8"))
            if not isinstance(obj, dict) or obj.get("kind") != "agent_msg":
                return
            if obj.get("from") == self.agent_id:
                return  # 忽略自己广播的消息
            to = obj.get("to")
            if to and to != self.agent_id:
                return  # 只收发给自己的消息
            # 复用官方 serialize/deserialize 契约（字段 from/to/type）
            msg = AgentMessage.deserialize(obj.get("message"))
            if msg is None:
                return
            with self._lock:
                self._message_queue.push(msg)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("[AgentComm] %s 网络消息解析失败: %s", self.agent_id, e)


__all__ = ["AgentCommunicationAdapter"]
