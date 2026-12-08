# -*- coding: utf-8 -*-
"""
分布式计算协议层 — 正本（补丁37 转正）

背景：原 common/L4_0_engines/infra/distributed/compute/__init__.py 中
MessageProtocol/ComputeResult/TaskType 均为 pass 占位类，ComputeTask 被错误
重导出为 hardware 引擎的 IR 任务类（ir_node 接口），导致
L5DistributedComputeWorker（TCP worker）运行即崩 —— "注册无生产调用点"根因。

本文件落地真实协议：
  MessageProtocol    — 定长4字节头 + UTF-8 JSON 体的 TCP 帧协议
  TaskType           — 任务类型枚举（与 worker.execute 的 handlers 对齐）
  ComputeTask        — 任务数据类（task_type/task_id/payload + from_json/to_json）
  ComputeResult      — 结果数据类（task_id/node_id/success/result_data/error/elapsed_ms）
  ComputeDispatcher  — 客户端：向 worker 发送 ping/execute/shutdown

用法（worker 侧协议不变，见 L5_2_services/distributed/compute/worker.py）：
  MessageProtocol.unpack_stream(conn, timeout=30)  → str|None
  MessageProtocol.pack(json_str)                   → bytes
"""
from __future__ import annotations

import json
import socket
import struct
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 1. 任务类型 — 与 worker.execute 的 handlers 对齐
# ═══════════════════════════════════════════════════════════

class TaskType(Enum):
    COMPUTE_CPU = "compute_cpu"        # numpy 矩阵乘法/FFT/排序
    COMPUTE_VISION = "compute_vision"  # opencv 图像处理
    COMPUTE_LEARN = "compute_learn"    # torch 梯度回传基准
    COMPUTE_SEARCH = "compute_search"  # 联网搜索（经网关）
    SENSE_SENSOR = "sense_sensor"      # 传感器状态采集
    SENSE_SCREEN = "sense_screen"      # 屏幕/状态采集
    # [C2 接口预留] C 档第三步分布式优化器/权重同步占位枚举；
    # 本档仅登记类型，不实现 handler（worker 侧收到走默认兜底）。
    WEIGHT_SYNC = "weight_sync"


# ═══════════════════════════════════════════════════════════
# 2. 任务 / 结果数据类
# ═══════════════════════════════════════════════════════════

@dataclass
class ComputeTask:
    task_type: TaskType
    payload: Dict[str, Any] = field(default_factory=dict)
    task_id: str = ""

    def __post_init__(self):
        if not self.task_id:
            self.task_id = f"task_{int(time.time()*1000)}_{uuid.uuid4().hex[:8]}"

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "ComputeTask":
        return cls(
            task_type=TaskType(data.get("task_type", TaskType.COMPUTE_CPU.value)),
            payload=data.get("payload", {}),
            task_id=data.get("task_id", ""),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type.value,
            "payload": self.payload,
        }


@dataclass
class ComputeResult:
    task_id: str
    node_id: str
    success: bool
    result_data: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    elapsed_ms: float = 0.0

    def to_json(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "node_id": self.node_id,
            "success": self.success,
            "result_data": self.result_data,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
        }


# ═══════════════════════════════════════════════════════════
# 3. 帧协议 — 定长4字节大端长度头 + UTF-8 JSON 体
# ═══════════════════════════════════════════════════════════

class MessageProtocol:
    """TCP 帧协议：pack 组帧，unpack_stream 逐帧读。"""

    HEADER = struct.Struct(">I")  # 4字节大端无符号长度

    @staticmethod
    def pack(msg_str: str) -> bytes:
        """将字符串组帧为 [4字节长度][UTF-8 体]。"""
        body = msg_str.encode("utf-8")
        return MessageProtocol.HEADER.pack(len(body)) + body

    @staticmethod
    def unpack_stream(conn: socket.socket, timeout: float = 30.0) -> Optional[str]:
        """从连接读一帧；超时/关闭返回 None。返回 JSON 字符串（未解析）。"""
        conn.settimeout(timeout)
        try:
            header = conn.recv(MessageProtocol.HEADER.size)
        except socket.timeout as e:
            _logger.warning("unpack_stream 执行失败: %s", e)
            return None
        except OSError as e:
            _logger.warning("unpack_stream 执行失败: %s", e)
            return None
        if not header or len(header) < MessageProtocol.HEADER.size:
            return None
        (length,) = MessageProtocol.HEADER.unpack(header)
        if length <= 0 or length > 64 * 1024 * 1024:
            return None
        body = b""
        while len(body) < length:
            chunk = conn.recv(length - len(body))
            if not chunk:
                return None
            body += chunk
        try:
            return body.decode("utf-8")
        except UnicodeDecodeError as e:
            _logger.warning("unpack_stream 执行失败: %s", e)
            return None


# ═══════════════════════════════════════════════════════════
# 4. 客户端分发器 — 向 worker 发送 ping/execute/shutdown
# ═══════════════════════════════════════════════════════════

class ComputeDispatcher:
    """分布式计算客户端：连接 L5DistributedComputeWorker 并下发任务。

    用法：
      dispatcher = ComputeDispatcher(host="127.0.0.1", port=9750)
      resp = dispatcher.ping()
      resp = dispatcher.execute(ComputeTask(TaskType.COMPUTE_CPU, {"op": "matmul", "size": 128}))
      dispatcher.shutdown()
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9750,
                 node_id: str = "master", timeout: float = 30.0):
        self.host = host
        self.port = port
        self.node_id = node_id
        self.timeout = timeout

    def _request(self, cmd: str, task: Optional[ComputeTask] = None) -> Dict[str, Any]:
        """单次请求-应答。连接失败抛 ConnectionError。"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect((self.host, self.port))
            payload = {"cmd": cmd}
            if task is not None:
                payload["task"] = task.to_json()
            sock.sendall(MessageProtocol.pack(json.dumps(payload)))
            resp = MessageProtocol.unpack_stream(sock, timeout=self.timeout)
            if resp is None:
                raise ConnectionError(f"worker {self.host}:{self.port} 无响应")
            return json.loads(resp)
        finally:
            sock.close()

    def ping(self) -> Dict[str, Any]:
        return self._request("ping")

    def execute(self, task: ComputeTask) -> Dict[str, Any]:
        return self._request("execute", task)

    def shutdown(self) -> Dict[str, Any]:
        return self._request("shutdown")


__all__ = [
    "TaskType", "ComputeTask", "ComputeResult",
    "MessageProtocol", "ComputeDispatcher",
]
