# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class ResourceUsage:
    timestamp: float
    cpu_usage: float
    memory_usage: float
    memory_total: float
    memory_available: float
    gpu_usage: List[Dict[str, Any]] = None
    npu_usage: List[Dict[str, Any]] = None
    network_sent: int = 0
    network_recv: int = 0


@dataclass
class TaskPerformance:
    task_id: str
    task_type: str
    priority: int
    start_time: float
    end_time: float
    execution_time: float
    status: str
    error: str = None
