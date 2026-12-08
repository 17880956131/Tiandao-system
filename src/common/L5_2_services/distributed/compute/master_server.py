# -*- coding: utf-8 -*-
"""分布式计算主脑服务端 — 监听 Worker 连接，下发计算任务

本机运行，监听 0.0.0.0:9750，接收手机 Worker 的注册和心跳。
"""
from __future__ import annotations

import json
import logging
import socket
import threading
import time
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class DistributedMasterServer:
    """分布式计算主脑服务端"""

    def __init__(self, host: str = "0.0.0.0", port: int = 9750):
        self.host = host
        self.port = port
        self._server: Optional[socket.socket] = None
        self._running = False
        self._workers: Dict[str, dict] = {}  # node_id -> {socket, info, last_heartbeat}
        self._lock = threading.Lock()

    def start(self):
        """启动服务端"""
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind((self.host, self.port))
        self._server.listen(5)
        self._running = True
        logger.info("[Master] 服务端启动，监听 %s:%d", self.host, self.port)

        # 启动接受连接线程
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def stop(self):
        """停止服务端"""
        self._running = False
        if self._server:
            self._server.close()
        with self._lock:
            for node_id, info in self._workers.items():
                info["socket"].close()
            self._workers.clear()
        logger.info("[Master] 服务端已停止")

    def _accept_loop(self):
        """接受 Worker 连接"""
        while self._running:
            try:
                client, addr = self._server.accept()
                logger.info("[Master] 新 Worker 连接: %s:%d", addr[0], addr[1])
                threading.Thread(
                    target=self._handle_worker, args=(client, addr), daemon=True
                ).start()
            except Exception as e:
                if self._running:
                    logger.warning("[Master] 接受连接失败: %s", e)
                break

    def _handle_worker(self, sock: socket.socket, addr: tuple):
        """处理 Worker 连接"""
        buffer = b""
        node_id = None

        try:
            while self._running:
                data = sock.recv(4096)
                if not data:
                    break
                buffer += data

                # 按行解析 JSON
                while b"\n" in buffer or len(buffer) > 0:
                    try:
                        message = json.loads(buffer.decode("utf-8"))
                        buffer = b""
                    except json.JSONDecodeError:
                        # 数据不完整，等待更多
                        break

                    msg_type = message.get("type")
                    if msg_type == "REGISTER":
                        node_id = message.get("node_id")
                        device = message.get("device", {})
                        capabilities = message.get("capabilities", [])
                        with self._lock:
                            self._workers[node_id] = {
                                "socket": sock,
                                "addr": addr,
                                "device": device,
                                "capabilities": capabilities,
                                "last_heartbeat": time.time(),
                            }
                        logger.info(
                            "[Master] Worker 注册: %s (%s %s), 能力: %s",
                            node_id,
                            device.get("brand", "?"),
                            device.get("model", "?"),
                            capabilities,
                        )

                    elif msg_type == "HEARTBEAT":
                        node_id = message.get("node_id")
                        with self._lock:
                            if node_id in self._workers:
                                self._workers[node_id]["last_heartbeat"] = time.time()
                        logger.debug("[Master] 心跳: %s", node_id)

                    elif msg_type == "RESULT":
                        task_id = message.get("task_id")
                        result = message.get("result")
                        logger.info("[Master] 任务结果: task=%s, result=%s", task_id, result)

        except Exception as e:
            logger.warning("[Master] Worker 连接错误: %s", e)
        finally:
            if node_id:
                with self._lock:
                    if node_id in self._workers:
                        del self._workers[node_id]
                        logger.info("[Master] Worker 断开: %s", node_id)
            sock.close()

    def list_workers(self) -> Dict[str, dict]:
        """列出所有在线 Worker"""
        with self._lock:
            return {
                node_id: {
                    "device": info["device"],
                    "capabilities": info["capabilities"],
                    "last_heartbeat": info["last_heartbeat"],
                }
                for node_id, info in self._workers.items()
            }

    def send_task(self, node_id: str, task_type: str, payload: dict, task_id: str = None) -> bool:
        """向指定 Worker 下发任务"""
        if task_id is None:
            task_id = f"task_{int(time.time())}"

        with self._lock:
            if node_id not in self._workers:
                logger.warning("[Master] Worker 不在线: %s", node_id)
                return False
            sock = self._workers[node_id]["socket"]

        task = json.dumps({
            "task_id": task_id,
            "type": task_type,
            "payload": payload,
        }) + "\n"
        try:
            sock.send(task.encode("utf-8"))
            logger.info("[Master] 任务已下发: %s -> %s", task_id, node_id)
            return True
        except Exception as e:
            logger.warning("[Master] 下发任务失败: %s", e)
            return False


# 全局单例
_master: Optional[DistributedMasterServer] = None


def get_master() -> DistributedMasterServer:
    global _master
    if _master is None:
        _master = DistributedMasterServer()
    return _master


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    master = DistributedMasterServer()
    master.start()
    print("主脑服务端已启动，监听 0.0.0.0:9750")
    print("等待 Worker 连接...")
    try:
        while True:
            time.sleep(5)
            workers = master.list_workers()
            if workers:
                print(f"在线 Worker: {list(workers.keys())}")
    except KeyboardInterrupt:
        master.stop()
