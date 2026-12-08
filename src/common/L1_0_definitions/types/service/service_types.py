# -*- coding: utf-8 -*-
"""服务适配器类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict
import time


class ServiceStatus(str, Enum):
    UNINITIALIZED = "uninitialized"
    INITIALIZING = "initializing"
    READY = "ready"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


class ServiceErrorCode(str, Enum):
    SUCCESS = "SUCCESS"
    INVALID_PARAMS = "INVALID_PARAMS"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    TIMEOUT = "TIMEOUT"
    RESOURCE_ERROR = "RESOURCE_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"


@dataclass
class ServiceHealth:
    status: ServiceStatus
    available: bool
    uptime: float = 0.0
    last_check: float = field(default_factory=time.time)
    details: Dict[str, Any] = field(default_factory=dict)


__all__ = ["ServiceStatus", "ServiceErrorCode", "ServiceHealth"]
