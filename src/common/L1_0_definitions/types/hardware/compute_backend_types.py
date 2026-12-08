# -*- coding: utf-8 -*-
"""计算后端 — 类型定义（L1 定义层）

从 L4_0_engines.hardware.compute.backend 下沉的纯数据类型，包含：
  - ComputeDeviceInfo: 计算设备信息
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class ComputeDeviceInfo:
    device_type: str
    device_name: str
    is_gpu: bool = False
    memory_gb: float = 0.0
    compute_units: int = 0
    details: Dict[str, Any] = field(default_factory=dict)
