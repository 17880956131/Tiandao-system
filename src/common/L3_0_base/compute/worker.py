# -*- coding: utf-8 -*-
"""分布式计算 Worker 基类 — L3 层统一接口"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule


class L3BaseComputeWorker(BaseModule):
    """分布式计算 Worker 基类 — 在子节点运行的 Worker"""

    def __init__(self, node_id: str, host: str = "127.0.0.1", port: int = 9750):
        super().__init__(name=f"ComputeWorker_{node_id}")
        self.node_id = node_id
        self.host = host
        self.port = port
        self._running = False

    @abstractmethod
    def start(self):
        """启动 Worker"""
        ...

    @abstractmethod
    def stop(self):
        """停止 Worker"""
        ...

    @abstractmethod
    def execute(self, task: Any) -> Dict:
        """执行计算任务"""
        ...


__all__ = []
