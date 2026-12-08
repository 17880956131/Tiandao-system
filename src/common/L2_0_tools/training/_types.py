# -*- coding: utf-8 -*-
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# P1-2 fix: 从 L1 导入（原为 L1 从 L2 导入，导致循环）
from common.L1_0_definitions.types.training_types import DifficultyLevel, CurriculumEntry


# P1-2 fix: CurriculumEntry 已下沉至 L1，此处仅做 re-export
# 原 L2 定义已删除

@dataclass
class TelemetrySnapshot:
    timestamp: float = field(default_factory=time.time)
    training_steps: int = 0
    training_loss: float = 1.0
    training_consistency: float = 0.0
    training_source: str = "synthetic"
    training_samples: int = 0
    dual_cross_consistency: float = 0.0
    dual_web_queries: int = 0
    dual_triple_passed: int = 0
    system_modules: int = 0
    system_cognitive: bool = False
    system_kg: bool = False
    devices_active: int = 0
    devices_total: int = 0
    camera_active: bool = False
    memory_count: int = 0
    kg_nodes: int = 0
    state_tick: int = 0
    weight_injections: int = 0
    uptime_s: float = 0.0
