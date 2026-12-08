# -*- coding: utf-8 -*-
"""资源调度类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Optional


class ComputeDeviceType(Enum):
    CPU = 'cpu'
    GPU = 'gpu'
    NPU = 'npu'
    TPU = 'tpu'


DeviceType = ComputeDeviceType


class DeviceStatus(Enum):
    IDLE = 'idle'
    BUSY = 'busy'
    ERROR = 'error'
    UNAVAILABLE = 'unavailable'


@dataclass
class SchedulableDevice:
    device_id: int
    device_type: ComputeDeviceType
    name: str
    memory_total: int
    memory_used: int
    status: DeviceStatus
    utilization: float = 0.0
    temperature: float = 0.0


from common.L4_0_engines.hardware.compute.dynamic.compute.engine_core import ComputeTask


@dataclass
class TaskResult:
    task_id: str
    success: bool
    result: Optional[Any] = None
    error: Optional[str] = None
    device_id: int = -1
    duration: float = 0.0


__all__ = [
    "ComputeDeviceType", "DeviceType", "DeviceStatus",
    "SchedulableDevice", "ComputeTask", "TaskResult",
]
