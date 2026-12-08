"""
engine.py
异步并行处理引擎
支持大规模并发请求
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Dict, Optional, TYPE_CHECKING
_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from common.L4_0_engines.cognitive.security.matrix import IsolatedServiceMatrix

_l = logging.getLogger(__name__)


class AsyncParallelEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。AsyncParallelEngine是异步并行处理引擎，线程池+进程池，为安全子系统提供异步并发能力。)
    异步并行处理引擎
    支持大规模并发请求
    """

    def __init__(self, max_workers: int = 100,
                 service_matrix: "Optional[IsolatedServiceMatrix]" = None):
        self.max_workers = max_workers

        self.thread_pool = ThreadPoolExecutor(max_workers=max_workers)
        self.process_pool = ProcessPoolExecutor(max_workers=max_workers // 2)

        self.request_queue = queue.Queue(maxsize=10000)
        self.result_queue = queue.Queue(maxsize=5000)

        self.workers = []
        self.running = False

        # 服务矩阵（构造函数注入，替代全局变量）
        self.service_matrix = service_matrix

        self.stats = {
            'total_requests': 0,
            'active_requests': 0,
            'avg_latency': 0,
            'error_count': 0
        }

    def start(self):
        """启动引擎"""
        self.running = True

        for i in range(self.max_workers):
            worker = threading.Thread(target=self._worker_loop, name=f"worker-{i}")
            worker.daemon = True
            worker.start()
            self.workers.append(worker)

        print(f"🚀 异步并行引擎启动 | 工作线程: {self.max_workers}")

    def _worker_loop(self):
        """工作线程循环"""
        while self.running:
            try:
                request = self.request_queue.get(timeout=1)

                start_time = time.time()
                self.stats['active_requests'] += 1

                try:
                    result = self._process_request(request)

                    self.result_queue.put({
                        'request_id': request['request_id'],
                        'result': result,
                        'latency': time.time() - start_time
                    })

                except Exception as e:
                    self.result_queue.put({
                        'request_id': request['request_id'],
                        'error': str(e),
                        'latency': time.time() - start_time
                    })
                    self.stats['error_count'] += 1

                finally:
                    self.stats['active_requests'] -= 1
                    self.stats['total_requests'] += 1

                    latency = time.time() - start_time
                    self.stats['avg_latency'] = self.stats['avg_latency'] * 0.99 + latency * 0.01

            except queue.Empty as e:
                _logger.warning("_worker_loop 执行失败: %s", e)
                continue

    def _process_request(self, request):
        """处理单个请求"""
        user_id = request['user_id']
        input_data = request['input_data']

        service = self.service_matrix.get_service_instance(user_id)

        return service.process(input_data)

    def submit_sync(self, request, timeout: float = 30):
        """同步提交请求"""
        self.request_queue.put(request)

        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                result = self.result_queue.get(timeout=1)
                if result['request_id'] == request['request_id']:
                    if 'error' in result:
                        raise Exception(result['error'])
                    return result['result']
            except queue.Empty as e:
                _logger.warning("submit_sync 执行失败: %s", e)
                continue

        raise TimeoutError("请求超时")

    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            'total_requests': self.stats['total_requests'],
            'active_requests': self.stats['active_requests'],
            'avg_latency_ms': self.stats['avg_latency'] * 1000,
            'queue_size': self.request_queue.qsize(),
            'error_count': self.stats['error_count'],
            'workers': len(self.workers)
        }

    def stop(self):
        """停止引擎"""
        self.running = False
        self.thread_pool.shutdown(wait=True)
        self.process_pool.shutdown(wait=True)


__all__ = ['AsyncParallelEngine']
