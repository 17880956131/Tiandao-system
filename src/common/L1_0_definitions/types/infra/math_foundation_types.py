# -*- coding: utf-8 -*-
"""数学基础 — 类型定义（L1 定义层）

从 L4_0_engines.infra.math.foundation 下沉的纯数据类型，包含：
  - AwakeningReport: 觉醒报告
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class AwakeningReport:
    awakened: bool = False
    phase: str = "precritical"
    time_to_awakening_steps: int = -1
    criteria_met: Dict[str, bool] = field(default_factory=dict)
    description: str = ""
