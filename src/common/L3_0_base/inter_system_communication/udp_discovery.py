# -*- coding: utf-8 -*-
"""
UDP广播局域网自动发现

P144: 基于UDP广播的局域网实例自动发现，无需中心化服务器。

功能：
1. 定期发送UDP广播声明自己的存在和能力
2. 监听UDP广播发现其他实例
3. 维护发现的实例列表（带超时清理）
4. 支持能力声明和服务端口信息

使用方式：
    from common.L3_0_base.inter_system_communication.udp_discovery import UDPDiscovery

    discovery = UDPDiscovery(port=50000, broadcast_interval=5)
    discovery.start(capability)

    # 发现其他实例
    instances = discovery.get_discovered_instances()

    discovery.stop()
"""
from __future__ import annotations

import json
import logging
import socket
import threading
import time
from typing import Any, Dict, List, Optional

from .capability import SystemCapability

_logger = logging.getLogger(__name__)


class UDPDiscovery:
    """UDP广播局域网自动发现

    无需中心化服务器，实例之间通过UDP广播互相发现。
    """

    DEFAULT_PORT = 50000
    DEFAULT_BROADCAST_INTERVAL = 5.0  # 秒
    DEFAULT_TIMEOUT = 15.0  # 实例超时时间（秒）
    BUFFER_SIZE = 4096

    def __init__(self, port: int = DEFAULT_PORT,
                 broadcast_interval: float = DEFAULT_BROADCAST_INTERVAL,
                 timeout: float = DEFAULT_TIMEOUT):
        self._port = port
        self._broadcast_interval = broadcast_interval
        self._timeout = timeout

        self._capability: Optional[SystemCapability] = None
        self._discovered: Dict[str, Dict[str, Any]] = {}  # instance_id -> {capability, last_seen, address}
        self._lock = threading.Lock()

        self._broadcast_socket: Optional[socket.socket] = None
        self._listen_socket: Optional[socket.socket] = None
        self._broadcast_thread: Optional[threading.Thread] = None
        self._listen_thread: Optional[threading.Thread] = None
        self._cleanup_thread: Optional[threading.Thread] = None
        self._running = False

    def start(self, capability: SystemCapability):
        """启动UDP发现

        Args:
            capability: 本实例的能力声明
        """
        if self._running:
            return

        self._capability = capability
        self._running = True

        # 创建广播socket
        self._broadcast_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._broadcast_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

        # 创建监听socket
        self._listen_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._listen_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._listen_socket.bind(("", self._port))
        except OSError as e:
            _logger.warning("[P144] UDP监听端口绑定失败: %s", e)
            self._listen_socket = None

        # 启动线程
        self._broadcast_thread = threading.Thread(target=self._broadcast_loop, daemon=True)
        self._broadcast_thread.start()

        if self._listen_socket:
            self._listen_thread = threading.Thread(target=self._listen_loop, daemon=True)
            self._listen_thread.start()

        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._cleanup_thread.start()

        _logger.info(
            "[P144] UDP发现启动: port=%d, instance=%s",
            self._port, capability.instance_id,
        )

    def stop(self):
        """停止UDP发现"""
        self._running = False

        if self._broadcast_socket:
            self._broadcast_socket.close()
            self._broadcast_socket = None

        if self._listen_socket:
            self._listen_socket.close()
            self._listen_socket = None

        # 等待线程结束
        for thread in [self._broadcast_thread, self._listen_thread, self._cleanup_thread]:
            if thread:
                thread.join(timeout=2)

        _logger.info("[P144] UDP发现停止")

    def _broadcast_loop(self):
        """广播循环：定期发送能力声明"""
        while self._running:
            try:
                if self._capability and self._broadcast_socket:
                    message = {
                        "type": "capability_broadcast",
                        "capability": self._capability.to_dict(),
                        "timestamp": time.time(),
                    }
                    data = json.dumps(message).encode("utf-8")
                    self._broadcast_socket.sendto(data, ("<broadcast>", self._port))
                    _logger.debug("[P144] UDP广播发送: %s", self._capability.instance_id)
            except Exception as e:
                _logger.debug("[P144] UDP广播失败: %s", e)

            time.sleep(self._broadcast_interval)

    def _listen_loop(self):
        """监听循环：接收其他实例的广播"""
        while self._running and self._listen_socket:
            try:
                data, addr = self._listen_socket.recvfrom(self.BUFFER_SIZE)
                message = json.loads(data.decode("utf-8"))

                if message.get("type") == "capability_broadcast":
                    cap_data = message.get("capability", {})
                    instance_id = cap_data.get("instance_id", "")

                    # 忽略自己的广播
                    if self._capability and instance_id == self._capability.instance_id:
                        continue

                    capability = SystemCapability.from_dict(cap_data)
                    with self._lock:
                        self._discovered[instance_id] = {
                            "capability": capability,
                            "last_seen": time.time(),
                            "address": addr[0],
                        }
                    _logger.debug(
                        "[P144] 发现实例: %s (%s)",
                        capability.instance_name, addr[0],
                    )
            except Exception as e:
                if self._running:
                    _logger.debug("[P144] UDP监听失败: %s", e)

    def _cleanup_loop(self):
        """清理循环：移除超时的实例"""
        while self._running:
            try:
                now = time.time()
                with self._lock:
                    expired = [
                        inst_id for inst_id, info in self._discovered.items()
                        if now - info["last_seen"] > self._timeout
                    ]
                    for inst_id in expired:
                        del self._discovered[inst_id]
                        _logger.debug("[P144] 实例超时移除: %s", inst_id)
            except Exception as e:
                _logger.debug("[P144] 清理失败: %s", e)

            time.sleep(self._timeout / 3)

    def get_discovered_instances(self) -> List[Dict[str, Any]]:
        """获取所有发现的实例

        Returns:
            实例列表，每个包含capability、last_seen、address
        """
        with self._lock:
            return [
                {
                    "instance_id": inst_id,
                    "capability": info["capability"],
                    "last_seen": info["last_seen"],
                    "address": info["address"],
                }
                for inst_id, info in self._discovered.items()
            ]

    def get_discovered_capabilities(self) -> List[SystemCapability]:
        """获取发现的实例能力声明列表"""
        with self._lock:
            return [info["capability"] for info in self._discovered.values()]

    def find_by_requirements(self, requirements: Dict[str, Any]) -> List[SystemCapability]:
        """根据能力需求查找匹配的实例"""
        capabilities = self.get_discovered_capabilities()
        scored = [
            (cap.get_capability_score(requirements), cap)
            for cap in capabilities
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [cap for score, cap in scored if score > 0]

    def get_discovered_count(self) -> int:
        """获取发现的实例数量"""
        with self._lock:
            return len(self._discovered)

    def is_running(self) -> bool:
        """是否正在运行"""
        return self._running
