# -*- coding: utf-8 -*-
"""四层记忆 — 类型定义（L1 定义层）

从 L5_0_core.memory.hall.layer 下沉的纯数据类型，包含：
  - HallType: 记忆大厅类型枚举
  - FourLayerMemoryConfig: 四层记忆栈配置
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class HallType(Enum):
    DECISION = "decision"
    PREFERENCE = "preference"
    MILESTONE = "milestone"
    EXPERIMENT = "experiment"
    INCIDENT = "incident"
    INSIGHT = "insight"
    OTHER = "other"


@dataclass
class FourLayerMemoryConfig:
    l0_identity_max_chars: int = 200
    l1_story_max_closets: int = 10
    l2_on_demand_max_drawers: int = 30
    l3_deep_search_max: int = 50
    hall_type_l1: List[HallType] = field(default_factory=lambda: [
        HallType.DECISION, HallType.MILESTONE, HallType.INCIDENT,
    ])
