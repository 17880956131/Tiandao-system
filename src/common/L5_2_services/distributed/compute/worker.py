# -*- coding: utf-8 -*-
"""分布式计算 Worker - 在子节点运行的 Worker 进程"""

import json
import socket
import threading
import time
from typing import Dict
import importlib

import numpy as np

from common.L3_0_base.compute.worker import L3BaseComputeWorker as BaseComputeWorker

_global_compute = importlib.import_module('common.L5_2_services.global.compute.network.compute')
ComputeResult = _global_compute.ComputeResult
ComputeTask = _global_compute.ComputeTask
MessageProtocol = _global_compute.MessageProtocol
TaskType = _global_compute.TaskType


import logging
_logger = logging.getLogger(__name__)
class L5DistributedComputeWorker(BaseComputeWorker):
    """在子节点运行的 Worker — 通过 TCP 接收主脑的任务"""

    def __init__(self, node_id: str, host: str = "127.0.0.1", port: int = 9750):
        self.node_id = node_id
        self.host = host
        self.port = port
        self._running = False
        self._sock = None
        self._has_cv2 = False
        self._has_torch = False
        try:
            import cv2
            self._has_cv2 = True
        except ImportError as e:
            _logger.debug("__init__ 操作失败: %s", e)
        try:
            import torch
            self._has_torch = True
        except ImportError as e:
            _logger.debug("__init__ 操作失败: %s", e)

    def _execute_cpu(self, task: ComputeTask) -> Dict:
        """CPU运算: numpy矩阵乘法/加法/FFT"""
        op = task.payload.get("op", "matmul")
        size = task.payload.get("size", 128)
        data = task.payload.get("data", None)

        t0 = time.time()
        if op == "matmul":
            a = np.random.randn(size, size).astype(np.float32) if data is None else np.array(data[:size * size]).reshape(size, size)
            b = np.random.randn(size, size).astype(np.float32)
            result = np.dot(a, b)
        elif op == "fft":
            a = np.random.randn(size).astype(np.float32) if data is None else np.array(data[:size])
            result = np.abs(np.fft.rfft(a))
        elif op == "sort":
            a = np.random.randn(size * 100).astype(np.float32) if data is None else np.array(data)
            result = np.sort(a)
        else:
            a = np.random.randn(size, size).astype(np.float32)
            result = a.T @ a
        dt = (time.time() - t0) * 1000
        return {"shape": str(result.shape), "mean": float(np.mean(result)), "op": op, "elapsed_ms": dt}

    def _execute_vision(self, task: ComputeTask) -> Dict:
        if not self._has_cv2:
            return {"error": "opencv not available"}
        import cv2
        raw = task.payload.get("image_data", None)
        op = task.payload.get("op", "histogram")
        if raw:
            import base64
            img = cv2.imdecode(np.frombuffer(base64.b64decode(raw), np.uint8), cv2.IMREAD_COLOR)
        else:
            img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        t0 = time.time()
        if op == "histogram":
            hist = cv2.calcHist([img], [0, 1, 2], None, [32, 32, 32], [0, 256, 0, 256, 0, 256])
            result = {"hist_mean": float(np.mean(hist))}
        elif op == "edge":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            result = {"edge_ratio": float(np.sum(edges > 0) / edges.size)}
        elif op == "resize":
            small = cv2.resize(img, (160, 120))
            result = {"new_shape": list(small.shape)}
        else:
            result = {"op": op, "shape": list(img.shape)}
        dt = (time.time() - t0) * 1000
        result["elapsed_ms"] = dt
        return result

    def _execute_learn(self, task: ComputeTask) -> Dict:
        if not self._has_torch:
            return {"error": "torch not available"}
        import torch
        size = task.payload.get("size", 64)
        t0 = time.time()
        x = torch.randn(8, size, requires_grad=False)
        w = torch.randn(size, size, requires_grad=True)
        y = torch.randn(8, size)
        loss = torch.nn.functional.mse_loss(x @ w, y)
        loss.backward()
        dt = (time.time() - t0) * 1000
        return {"loss": float(loss.item()), "grad_norm": float(w.grad.norm().item()), "elapsed_ms": dt}

    def _execute_search(self, task: ComputeTask) -> Dict:
        """通过全局网关联网搜索, 不再直连 DuckDuckGo API"""
        query = task.payload.get("query", "最新新闻")
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.gateway import WebFetchGateway
            gateway = WebFetchGateway.get_instance()
            result = gateway.fetch(query)
            summary = result.get("summary", "")
            results = [summary[:200]] if summary else []
            return {"query": query, "results": results, "n_results": len(results),
                    "from_cache": result.get("from_cache", False)}
        except Exception as e:
            return {"query": query, "results": [], "error": str(e)}

    def _execute_sense(self, task: ComputeTask) -> Dict:
        sensor_type = task.payload.get("sensor", "all")
        result = {"node_id": self.node_id, "ts": time.time()}
        try:
            import psutil
            result["cpu_pct"] = psutil.cpu_percent(interval=0.1)
            result["ram_pct"] = psutil.virtual_memory().percent
            if hasattr(psutil, "sensors_battery"):
                b = psutil.sensors_battery()
                if b:
                    result["battery_pct"] = b.percent
        except ImportError:
            result["cpu_pct"] = 50.0
        return result

    def execute(self, task: ComputeTask) -> ComputeResult:
        handlers = {
            TaskType.COMPUTE_CPU: self._execute_cpu,
            TaskType.COMPUTE_VISION: self._execute_vision,
            TaskType.COMPUTE_LEARN: self._execute_learn,
            TaskType.COMPUTE_SEARCH: self._execute_search,
            TaskType.SENSE_SENSOR: self._execute_sense,
            TaskType.SENSE_SCREEN: self._execute_sense,
        }
        handler = handlers.get(task.task_type, self._execute_cpu)
        t0 = time.time()
        try:
            data = handler(task)
            success = "error" not in data
            return ComputeResult(task_id=task.task_id, node_id=self.node_id,
                                 success=success, result_data=data,
                                 elapsed_ms=(time.time() - t0) * 1000)
        except Exception as e:
            return ComputeResult(task_id=task.task_id, node_id=self.node_id,
                                 success=False, error=str(e),
                                 elapsed_ms=(time.time() - t0) * 1000)

    def run_server(self):
        """TCP服务器: 接收主脑的任务"""
        self._running = True
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen(5)
        server.settimeout(1.0)
        print(f"[{self.node_id}] Worker 启动: {self.host}:{self.port}")

        while self._running:
            try:
                conn, addr = server.accept()
                threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True).start()
            except socket.timeout:
                continue
            except Exception:
                break
        server.close()

    def _handle_client(self, conn: socket.socket, addr):
        while self._running:
            msg = MessageProtocol.unpack_stream(conn, timeout=30)
            if msg is None:
                break
            try:
                data = json.loads(msg)
                if data.get("cmd") == "ping":
                    result = {"status": "alive", "node_id": self.node_id}
                elif data.get("cmd") == "execute":
                    task = ComputeTask.from_json(data.get("task", {}))
                    exec_result = self.execute(task)
                    result = {"status": "ok", "task_id": task.task_id,
                              "success": exec_result.success,
                              "data": exec_result.result_data,
                              "elapsed_ms": exec_result.elapsed_ms}
                elif data.get("cmd") == "shutdown":
                    result = {"status": "bye"}
                    conn.sendall(MessageProtocol.pack(json.dumps(result)))
                    break
                else:
                    result = {"status": "unknown_cmd"}
                conn.sendall(MessageProtocol.pack(json.dumps(result)))
            except Exception:
                break
        conn.close()
