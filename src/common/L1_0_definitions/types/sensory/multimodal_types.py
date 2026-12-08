# -*- coding: utf-8 -*-
"""多模态传感器 — 类型定义（L1 定义层）

从 L4_1_models.sensory.variants.multimodal_sensors 下沉的纯数据类型，包含：
  - SensoryData: 多模态感知数据
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass
class SensoryData:
    visual: Optional[Any] = None
    audio: Optional[Any] = None
    touch: Optional[Tuple[int, int]] = None
    touch_gesture: str = "none"
    timestamp: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
