# -*- coding: utf-8 -*-
"""感知层（系统侧）- 持续感知引擎

将持续感知引擎从L4_0_engines下沉到L3_0_base，
符合系统侧/模型侧职责划分。
"""

from .always_on_perception_engine import (
    AlwaysOnPerceptionEngine,
    ULSStreamBuffer,
    EventDetector,
)
from .perception_cognitive_bridge import PerceptionCognitiveBridge

__all__ = [
    'AlwaysOnPerceptionEngine',
    'ULSStreamBuffer',
    'EventDetector',
    'PerceptionCognitiveBridge',
]
