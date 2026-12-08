# -*- coding: utf-8 -*-
"""
HTTP API服务发现模块

P144: 基于HTTP的跨网络实例发现和注册服务。

功能：
1. 实例注册：POST /api/discovery/register
2. 心跳更新：POST /api/discovery/heartbeat
3. 实例查询：GET /api/discovery/instances
4. 能力匹配：GET /api/discovery/match?requirements=...
5. 实例注销：DELETE /api/discovery/unregister/<instance_id>

使用方式：
    # 启动服务发现服务器
    server = DiscoveryServer(port=5000)
    server.start()

    # 客户端注册
    client = DiscoveryClient(server_url="http://192.168.1.100:5000")
    client.register(capability)
    instances = client.discover({"devices": ["gpu"]})
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional

try:
    from flask import Flask, request, jsonify
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False

from .capability import SystemCapability
from .discovery import ServiceRegistry

_logger = logging.getLogger(__name__)


class DiscoveryServer:
    """服务发现服务器

    基于Flask的HTTP服务，提供实例注册、心跳、查询等API。
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 5000,
                 heartbeat_timeout: float = 30.0):
        if not FLASK_AVAILABLE:
            raise ImportError("Flask未安装，无法启动服务发现服务器")

        self._host = host
        self._port = port
        self._registry = ServiceRegistry(heartbeat_timeout=heartbeat_timeout)
        self._app = Flask(__name__)
        self._server_thread: Optional[threading.Thread] = None
        self._running = False

        self._setup_routes()

    def _setup_routes(self):
        """设置API路由"""
        app = self._app

        @app.route("/api/discovery/register", methods=["POST"])
        def register():
            """注册实例"""
            try:
                data = request.get_json()
                cap = SystemCapability.from_dict(data)
                self._registry.register(cap)
                return jsonify({"success": True, "instance_id": cap.instance_id})
            except Exception as e:
                return jsonify({"success": False, "error": str(e)}), 400

        @app.route("/api/discovery/heartbeat", methods=["POST"])
        def heartbeat():
            """更新心跳和负载"""
            try:
                data = request.get_json()
                instance_id = data.get("instance_id")
                cpu = data.get("cpu_usage", 0.0)
                gpu = data.get("gpu_usage", 0.0)
                memory = data.get("memory_usage", 0.0)
                success = self._registry.update_heartbeat(instance_id, cpu, gpu, memory)
                return jsonify({"success": success})
            except Exception as e:
                return jsonify({"success": False, "error": str(e)}), 400

        @app.route("/api/discovery/instances", methods=["GET"])
        def get_instances():
            """获取所有活跃实例"""
            instances = self._registry.get_all_instances()
            return jsonify({
                "total": len(instances),
                "instances": [cap.to_dict() for cap in instances],
            })

        @app.route("/api/discovery/match", methods=["GET"])
        def match_instances():
            """根据能力需求查找匹配实例"""
            try:
                requirements_str = request.args.get("requirements", "{}")
                requirements = json.loads(requirements_str)
                instances = self._registry.find_by_capability(requirements)
                return jsonify({
                    "total": len(instances),
                    "instances": [
                        {
                            "instance_id": cap.instance_id,
                            "instance_name": cap.instance_name,
                            "score": cap.get_capability_score(requirements),
                            "capability": cap.to_dict(),
                        }
                        for cap in instances
                    ],
                })
            except Exception as e:
                return jsonify({"success": False, "error": str(e)}), 400

        @app.route("/api/discovery/unregister/<instance_id>", methods=["DELETE"])
        def unregister(instance_id):
            """注销实例"""
            success = self._registry.unregister(instance_id)
            return jsonify({"success": success})

        @app.route("/api/discovery/summary", methods=["GET"])
        def summary():
            """获取注册表摘要"""
            return jsonify(self._registry.get_summary())

        @app.route("/health", methods=["GET"])
        def health():
            """健康检查"""
            return jsonify({"status": "ok", "timestamp": time.time()})

    def start(self, block: bool = False):
        """启动服务器

        Args:
            block: 是否阻塞当前线程
        """
        if self._running:
            return

        self._running = True

        if block:
            self._app.run(host=self._host, port=self._port, debug=False)
        else:
            self._server_thread = threading.Thread(
                target=self._app.run,
                kwargs={"host": self._host, "port": self._port, "debug": False},
                daemon=True,
            )
            self._server_thread.start()
            _logger.info("服务发现服务器启动: %s:%d", self._host, self._port)

    def stop(self):
        """停止服务器"""
        self._running = False
        # Flask没有优雅停止的简单方法，依赖daemon线程
        _logger.info("服务发现服务器停止")

    def get_registry(self) -> ServiceRegistry:
        """获取服务注册表"""
        return self._registry


class DiscoveryClient:
    """服务发现客户端

    用于连接远程服务发现服务器，注册本实例并发现其他实例。
    """

    def __init__(self, server_url: str, timeout: float = 5.0):
        self._server_url = server_url.rstrip("/")
        self._timeout = timeout
        self._registered = False
        self._instance_id: Optional[str] = None

    def register(self, capability: SystemCapability) -> bool:
        """注册本实例到远程服务器"""
        try:
            import urllib.request
            data = json.dumps(capability.to_dict()).encode("utf-8")
            req = urllib.request.Request(
                f"{self._server_url}/api/discovery/register",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                result = json.loads(resp.read())
                if result.get("success"):
                    self._registered = True
                    self._instance_id = result.get("instance_id")
                    _logger.info("实例注册成功: %s", self._instance_id)
                    return True
                return False
        except Exception as e:
            _logger.warning("实例注册失败: %s", e)
            return False

    def heartbeat(self, cpu_usage: float, gpu_usage: float, memory_usage: float) -> bool:
        """发送心跳"""
        if not self._registered:
            return False
        try:
            import urllib.request
            data = json.dumps({
                "instance_id": self._instance_id,
                "cpu_usage": cpu_usage,
                "gpu_usage": gpu_usage,
                "memory_usage": memory_usage,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self._server_url}/api/discovery/heartbeat",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                result = json.loads(resp.read())
                return result.get("success", False)
        except Exception as e:
            _logger.debug("心跳发送失败: %s", e)
            return False

    def discover(self, requirements: Dict[str, Any]) -> List[Dict[str, Any]]:
        """发现满足能力需求的实例"""
        try:
            import urllib.request
            import urllib.parse
            params = urllib.parse.urlencode({"requirements": json.dumps(requirements)})
            url = f"{self._server_url}/api/discovery/match?{params}"
            with urllib.request.urlopen(url, timeout=self._timeout) as resp:
                result = json.loads(resp.read())
                return result.get("instances", [])
        except Exception as e:
            _logger.debug("实例发现失败: %s", e)
            return []

    def get_all_instances(self) -> List[Dict[str, Any]]:
        """获取所有活跃实例"""
        try:
            import urllib.request
            url = f"{self._server_url}/api/discovery/instances"
            with urllib.request.urlopen(url, timeout=self._timeout) as resp:
                result = json.loads(resp.read())
                return result.get("instances", [])
        except Exception as e:
            _logger.debug("获取实例列表失败: %s", e)
            return []

    def unregister(self) -> bool:
        """注销本实例"""
        if not self._registered or not self._instance_id:
            return False
        try:
            import urllib.request
            url = f"{self._server_url}/api/discovery/unregister/{self._instance_id}"
            req = urllib.request.Request(url, method="DELETE")
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                result = json.loads(resp.read())
                self._registered = not result.get("success", False)
                return result.get("success", False)
        except Exception as e:
            _logger.debug("实例注销失败: %s", e)
            return False

    def is_registered(self) -> bool:
        """是否已注册"""
        return self._registered
