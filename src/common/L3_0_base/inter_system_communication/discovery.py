# -*- coding: utf-8 -*-
"""
服务发现（Service Discovery）

P144: 天道系统实例之间的互相发现机制。

实现方式：
1. 本地注册表（进程内）：同一台机器上的多个实例
2. 网络广播（UDP multicast）：局域网内的实例发现
3. 中心化注册（HTTP API）：跨网络的实例注册和发现

当前实现：本地注册表 + 简单的HTTP服务发现
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional

from .capability import SystemCapability

_logger = logging.getLogger(__name__)


class ServiceRegistry:
    """服务注册表

    存储所有已知实例的能力声明和状态。
    支持本地（进程内）和远程（通过HTTP同步）两种模式。
    """

    def __init__(self, heartbeat_timeout: float = 30.0):
        self._instances: Dict[str, SystemCapability] = {}
        self._lock = threading.Lock()
        self._heartbeat_timeout = heartbeat_timeout

    def register(self, capability: SystemCapability) -> bool:
        """注册实例

        Args:
            capability: 实例的能力声明

        Returns:
            是否注册成功
        """
        with self._lock:
            self._instances[capability.instance_id] = capability
            _logger.info("实例注册: %s (%s)", capability.instance_id, capability.instance_name)
            return True

    def unregister(self, instance_id: str) -> bool:
        """注销实例"""
        with self._lock:
            if instance_id in self._instances:
                del self._instances[instance_id]
                _logger.info("实例注销: %s", instance_id)
                return True
            return False

    def update_heartbeat(self, instance_id: str, cpu_usage: float,
                         gpu_usage: float, memory_usage: float) -> bool:
        """更新实例心跳和负载"""
        with self._lock:
            if instance_id in self._instances:
                cap = self._instances[instance_id]
                cap.update_load(cpu_usage, gpu_usage, memory_usage)
                return True
            return False

    def get_instance(self, instance_id: str) -> Optional[SystemCapability]:
        """获取指定实例的能力声明"""
        with self._lock:
            return self._instances.get(instance_id)

    def get_all_instances(self) -> List[SystemCapability]:
        """获取所有活跃实例"""
        with self._lock:
            now = time.time()
            active = []
            expired = []
            for inst_id, cap in self._instances.items():
                if now - cap.last_heartbeat > self._heartbeat_timeout:
                    expired.append(inst_id)
                else:
                    active.append(cap)
            # 清理过期实例
            for inst_id in expired:
                del self._instances[inst_id]
                _logger.info("实例超时移除: %s", inst_id)
            return active

    def find_by_capability(self, requirements: Dict[str, Any]) -> List[SystemCapability]:
        """根据能力需求查找匹配的实例

        Args:
            requirements: 能力需求，如 {"devices": ["gpu"], "min_d_model": 256}

        Returns:
            按匹配度排序的实例列表
        """
        instances = self.get_all_instances()
        scored = [(cap.get_capability_score(requirements), cap) for cap in instances]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [cap for score, cap in scored if score > 0]

    def get_summary(self) -> Dict[str, Any]:
        """获取注册表摘要"""
        instances = self.get_all_instances()
        return {
            "total_instances": len(instances),
            "instances": [
                {
                    "id": cap.instance_id,
                    "name": cap.instance_name,
                    "status": cap.status,
                    "devices": cap.devices,
                    "d_model": cap.d_model,
                    "load": {
                        "cpu": cap.cpu_usage,
                        "gpu": cap.gpu_usage,
                        "memory": cap.memory_usage,
                    }
                }
                for cap in instances
            ]
        }


class ServiceDiscovery:
    """服务发现器

    负责：
    1. 本实例的注册和心跳
    2. 发现其他实例
    3. 查询匹配的实例
    """

    def __init__(self, capability: SystemCapability, registry: Optional[ServiceRegistry] = None):
        self._capability = capability
        self._registry = registry or ServiceRegistry()
        self._running = False
        self._heartbeat_thread: Optional[threading.Thread] = None

    def start(self, heartbeat_interval: float = 10.0):
        """启动服务发现（注册本实例 + 心跳线程）"""
        # 注册本实例
        self._registry.register(self._capability)
        self._running = True

        # 启动心跳线程
        def heartbeat_loop():
            while self._running:
                try:
                    self._registry.update_heartbeat(
                        self._capability.instance_id,
                        self._capability.cpu_usage,
                        self._capability.gpu_usage,
                        self._capability.memory_usage,
                    )
                except Exception as e:
                    _logger.debug("心跳更新失败: %s", e)
                time.sleep(heartbeat_interval)

        self._heartbeat_thread = threading.Thread(target=heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()
        _logger.info("服务发现启动: %s", self._capability.instance_id)

    def stop(self):
        """停止服务发现"""
        self._running = False
        self._registry.unregister(self._capability.instance_id)
        if self._heartbeat_thread:
            self._heartbeat_thread.join(timeout=5)
        _logger.info("服务发现停止: %s", self._capability.instance_id)

    def discover(self, requirements: Dict[str, Any]) -> List[SystemCapability]:
        """发现满足能力需求的实例"""
        return self._registry.find_by_capability(requirements)

    def get_registry(self) -> ServiceRegistry:
        """获取服务注册表"""
        return self._registry

    def register_remote(self, capability_json: str) -> bool:
        """注册远程实例（从JSON反序列化）"""
        try:
            cap = SystemCapability.from_json(capability_json)
            return self._registry.register(cap)
        except Exception as e:
            _logger.warning("远程实例注册失败: %s", e)
            return False
