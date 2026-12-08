# -*- coding: utf-8 -*-
"""
自优化硬件抽象层 — 类型定义

枚举 / 数据类:
  ParamType           — 参数类型枚举(int/float/category)
  HALParameter        — HAL可调参数描述
  HardwareFingerprint — 硬件指纹(GPS签名+性能指标)
  GAGeneration        — 遗传算法代际快照
"""
from __future__ import annotations

import time
import random
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Any, List, Tuple

import numpy as np


from common.L1_0_definitions.types.physics.inference_types import ParamType


@dataclass
class HALParameter:
    key: str
    type: ParamType
    low: float
    high: float
    step: float = 1.0
    categories: Optional[List[Any]] = None
    description: str = ""

    def random_value(self):
        if self.type == ParamType.CATEGORY and self.categories:
            return random.choice(self.categories)
        if self.type == ParamType.INT:
            return random.randint(int(self.low), int(self.high))
        return random.uniform(self.low, self.high)

    def clamp(self, value):
        if self.type == ParamType.CATEGORY:
            return value
        if self.type == ParamType.INT:
            return int(max(self.low, min(self.high, round(value / self.step) * self.step)))
        return max(self.low, min(self.high, value))


@dataclass
class EvolveHardwareFingerprint:
    gps_hash: str
    cpu_cores: int
    cpu_mhz: float
    ram_mb: int
    disk_mb: int
    has_gpu: bool
    mem_bandwidth_mbps: float
    disk_read_iops: float
    disk_write_iops: float
    cache_latency_ns: float
    platform: str
    arch: str
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.cpu_cores, self.cpu_mhz, self.ram_mb, self.disk_mb,
            int(self.has_gpu), self.mem_bandwidth_mbps, self.disk_read_iops,
            self.disk_write_iops, self.cache_latency_ns,
        ], dtype=np.float32)

    def distance_to(self, other: "HardwareFingerprint") -> float:
        a = (self.to_vector() - self.to_vector().mean()) / max(self.to_vector().std(), 1e-8)
        b = (other.to_vector() - other.to_vector().mean()) / max(other.to_vector().std(), 1e-8)
        return float(np.linalg.norm(a - b))


from common.L1_0_definitions.types.self_optimizing.hal_optimizer_types import GAGeneration

# [修复 2026-08-17 代码内部死引用专项] __all__/docstring 声明 HardwareFingerprint，实际类名为 EvolveHardwareFingerprint
HardwareFingerprint = EvolveHardwareFingerprint


__all__ = [
    "ParamType",
    "HALParameter",
    "HardwareFingerprint",
    "GAGeneration",
]
