# -*- coding: utf-8 -*-
"""机器人抓取力控制 — 类型定义（L1 定义层）

从 L4_0_engines.world.robotics.grip.force.controller 下沉的纯数据类型，包含：
  - GripPhase: 抓取阶段枚举
  - GripState: 抓取状态
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional


class GripPhase(str, Enum):
    APPROACH = "approach"
    CONTACT = "contact"
    ESTIMATE = "estimate"
    LIFT = "lift"
    ADJUST = "adjust"
    HOLD = "hold"
    RELEASE = "release"
    FAILED = "failed"


@dataclass
class GripState:
    phase: GripPhase = GripPhase.APPROACH
    grip_force: float = 0.0
    required_force: float = 0.0
    friction_coefficient: float = 0.0
    estimated_weight: float = 0.0
    slip_detected: bool = False
    crush_detected: bool = False
    stable: bool = False
    confidence: float = 0.0
    tactile: Optional[Any] = None
    iterations: int = 0
    elapsed_ms: float = 0.0
