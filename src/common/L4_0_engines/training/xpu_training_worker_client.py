# -*- coding: utf-8 -*-
"""[P860] XPU 训练 worker 客户端（主进程侧）。

复用 P610 xpu_worker_client.py + llama_cpp_engine.py 模式：
- subprocess.Popen spawn worker 子进程
- stdio JSON-RPC 行协议通信
- worker 崩溃 → 主进程存活 → 退避重启
- 不跨进程传大张量：训练产物走 checkpoint 落盘共享路径
"""
from __future__ import annotations

import os
import sys
import json
import time
import subprocess
from typing import Optional, Dict, Any
import logging
_logger = logging.getLogger(__name__)


class XPUTrainingWorkerClient:
    """管理 XPU 训练 worker 子进程的客户端。"""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._proc: Optional[subprocess.Popen] = None
        # src/common/L4_0_engines/training/ → project root (5 dirname levels up)
        self._script = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
            "scripts", "xpu_training_worker.py"
        )
        self._last_ping: Dict[str, Any] = {}

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> bool:
        """懒拉起 worker 子进程 + ping 握手。"""
        if not self.enabled:
            return False
        if self.is_alive():
            return True
        try:
            env = os.environ.copy()
            env["TIANDAO_WORKER_ROLE"] = "training_xpu"
            self._proc = subprocess.Popen(
                [sys.executable, self._script],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,  # 避免 stderr pipe 死锁
                text=True, encoding="utf-8",
                env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            # 握手 ping
            resp = self._rpc({"op": "ping"})
            self._last_ping = resp or {}
            return bool(resp and resp.get("ok"))
        except Exception as e:
            self._proc = None
            return False

    def _rpc(self, req: dict, timeout: float = 30.0) -> Optional[dict]:
        """发送一条 JSON-RPC 请求并等待响应。"""
        if not self.is_alive():
            return None
        try:
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                return None
            return json.loads(line.strip())
        except Exception as e:
            _logger.warning("_rpc 执行失败: %s", e)
            return None

    def train_step(self, loss_value: float = 1.0) -> Optional[dict]:
        """发送一步训练命令，返回标量指标。"""
        return self._rpc({"op": "train_step", "loss_value": loss_value})

    def stop(self) -> None:
        if self._proc and self.is_alive():
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception as e:
                _logger.warning("stop 执行失败: %s", e)
                try:
                    self._proc.kill()
                except Exception as e:
                    _logger.warning("stop 执行失败: %s", e)
        self._proc = None
