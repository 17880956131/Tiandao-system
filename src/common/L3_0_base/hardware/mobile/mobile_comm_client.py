# -*- coding: utf-8 -*-
"""P196 移动端轻量通讯客户端 — MobileCommClient

手机作为具身终端，与桌面主机（训练/推理服务）协作。
机制同步（复用桌面inter_system_communication协议格式），
实现轻量化（UDP发现广播 + HTTP心跳/任务上报，低资源占用）。

协议对齐：
  - 能力声明：SystemCapability的instance_id/instance_name/capabilities
  - 心跳：cpu/gpu/memory负载 + 移动端电池/温度
  - 任务：POST /v1/tasks 下发，GET /v1/tasks/<id> 回传结果

资源约束：单线程、超时短、失败静默降级（移动网络不稳定）。

创建：2026-09-07
"""
from __future__ import annotations

import json
import logging
import socket
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

_logger = logging.getLogger(__name__)


@dataclass
class MobileCommConfig:
    """移动端通讯配置（可配置文件覆盖）"""
    instance_id: str = ""
    instance_name: str = "mobile_embodied"
    multicast_group: str = "239.255.255.250"   # 桌面UDP发现组
    multicast_port: int = 37020                 # 桌面发现端口
    heartbeat_interval: float = 15.0            # 心跳间隔（秒，省电）
    http_timeout: float = 10.0
    capabilities: List[str] = field(default_factory=lambda: [
        "camera", "microphone", "speaker", "touchscreen",
        "imu", "battery", "network",
    ])


@dataclass
class MobileTask:
    """移动端任务（桌面主机下发）"""
    task_id: str
    task_type: str          # train / infer / collect / report
    payload: Dict[str, Any] = field(default_factory=dict)
    status: str = "pending"  # pending / running / done / failed
    result: Optional[Dict[str, Any]] = None


class MobileCommClient:
    """移动端轻量通讯客户端

    - announce(): UDP多播广播自身能力（桌面发现）
    - heartbeat(): HTTP上报负载（CPU/内存/电池/温度）
    - fetch_task(): 拉取待执行任务
    - report_result(): 回传任务结果
    - 事件驱动：无任务时低功耗待机
    """

    def __init__(self, config: Optional[MobileCommConfig] = None,
                 host: str = "127.0.0.1"):
        self.cfg = config or MobileCommConfig()
        if not self.cfg.instance_id:
            self.cfg.instance_id = "%s_%d" % (
                self.cfg.instance_name, int(time.time() * 1000) % 100000)
        self._host = host
        self._task_handler: Optional[Callable[[MobileTask], Dict]] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

    # ── 能力声明 ──

    def capability_payload(self, extra: Optional[Dict[str, Any]] = None
                           ) -> Dict[str, Any]:
        """构建能力声明（对齐桌面SystemCapability格式）"""
        payload = {
            "instance_id": self.cfg.instance_id,
            "instance_name": self.cfg.instance_name,
            "carrier_type": "mobile",
            "capabilities": self.cfg.capabilities,
            "timestamp": time.time(),
        }
        if extra:
            payload.update(extra)
        return payload

    # ── UDP发现广播 ──

    def announce(self, extra: Optional[Dict[str, Any]] = None) -> bool:
        """UDP多播广播自身能力（桌面Discovery可发现）"""
        try:
            msg = json.dumps(
                self.capability_payload(extra)).encode("utf-8")
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(1.0)
            ttl = struct_pack_byte(2)
            sock.setsockopt(socket.IPPROTO_IP,
                            socket.IP_MULTICAST_TTL, ttl)
            sock.sendto(msg, (self.cfg.multicast_group,
                              self.cfg.multicast_port))
            sock.close()
            return True
        except Exception as exc:
            _logger.debug("UDP广播失败(降级): %s", exc)
            return False

    # ── HTTP心跳 ──

    def heartbeat(self, cpu_usage: float = 0.0,
                  memory_usage: float = 0.0,
                  battery_percent: float = -1.0,
                  temperature_c: float = 0.0) -> bool:
        """上报负载（对齐桌面ServiceRegistry.update_heartbeat）"""
        try:
            payload = {
                "instance_id": self.cfg.instance_id,
                "cpu_usage": round(cpu_usage, 3),
                "memory_usage": round(memory_usage, 3),
                "battery_percent": battery_percent,
                "temperature_c": temperature_c,
                "timestamp": time.time(),
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                "http://%s/v1/mobile/heartbeat" % self._host,
                data=data, headers={"Content-Type": "application/json"},
                method="POST")
            with urllib.request.urlopen(req, timeout=self.cfg.http_timeout):
                return True
        except Exception as exc:
            _logger.debug("心跳上报失败(降级): %s", exc)
            return False

    # ── 任务拉取/回传 ──

    def fetch_task(self) -> Optional[MobileTask]:
        """拉取桌面主机下发的任务"""
        try:
            url = ("http://%s/v1/mobile/tasks?instance_id=%s"
                   % (self._host, self.cfg.instance_id))
            with urllib.request.urlopen(url,
                                        timeout=self.cfg.http_timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            if not data:
                return None
            return MobileTask(task_id=data["task_id"],
                              task_type=data.get("task_type", "infer"),
                              payload=data.get("payload", {}))
        except Exception as exc:
            _logger.debug("任务拉取失败(降级): %s", exc)
            return None

    def report_result(self, task: MobileTask) -> bool:
        """回传任务结果"""
        try:
            payload = {
                "instance_id": self.cfg.instance_id,
                "task_id": task.task_id,
                "status": task.status,
                "result": task.result,
                "timestamp": time.time(),
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                "http://%s/v1/mobile/tasks/%s" % (self._host, task.task_id),
                data=data, headers={"Content-Type": "application/json"},
                method="POST")
            with urllib.request.urlopen(req, timeout=self.cfg.http_timeout):
                return True
        except Exception as exc:
            _logger.debug("任务回传失败(降级): %s", exc)
            return False

    # ── 事件驱动循环 ──

    def register_task_handler(self, handler: Callable[[MobileTask],
                                                      Dict]) -> None:
        """注册任务处理函数（引擎/系统调用）"""
        self._task_handler = handler

    def run_loop(self, stop_event: Optional[threading.Event] = None,
                 cpu_provider: Optional[Callable[[], float]] = None,
                 battery_provider: Optional[Callable[[], float]] = None,
                 temperature_provider: Optional[Callable[[], float]] = None
                 ) -> None:
        """事件驱动循环：广播→心跳→任务处理（低功耗待机）"""
        self._running = True
        last_heartbeat = 0.0
        while self._running and (stop_event is None
                                 or not stop_event.is_set()):
            # 周期广播+心跳
            now = time.time()
            if now - last_heartbeat >= self.cfg.heartbeat_interval:
                self.announce()
                self.heartbeat(
                    cpu_usage=cpu_provider() if cpu_provider else 0.0,
                    battery_percent=(battery_provider()
                                     if battery_provider else -1.0),
                    temperature_c=(temperature_provider()
                                   if temperature_provider else 0.0))
                last_heartbeat = now
            # 任务处理
            task = self.fetch_task()
            if task is not None and self._task_handler is not None:
                try:
                    task.status = "running"
                    task.result = self._task_handler(task)
                    task.status = "done"
                except Exception as exc:
                    task.status = "failed"
                    task.result = {"error": str(exc)}
                self.report_result(task)
            time.sleep(1.0)  # 事件驱动待机（省电）

    def start(self, stop_event: Optional[threading.Event] = None,
              **providers) -> None:
        """后台启动循环"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self.run_loop, args=(stop_event,),
            kwargs=providers, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """停止循环"""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def struct_pack_byte(value: int) -> bytes:
    """UDP多播TTL打包"""
    import struct
    return struct.pack("b", value)
