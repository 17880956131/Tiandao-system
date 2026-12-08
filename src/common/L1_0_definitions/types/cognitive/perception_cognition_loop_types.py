# -*- coding: utf-8 -*-
"""感知认知循环类型定义 — L1 定义层版本

从 L4_0_engines.cognitive.perception.loops.cognition 下沉的纯类型:
  LoopPhase (str, Enum)
  LoopStep (dataclass)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import LoopPhase


from common.L4_0_engines.desktop.mano._types import LoopStep


# 域前缀别名 — 消除与 unified_perception_loop 的命名歧义
PerceptionCognitionLoopPhase = LoopPhase

__all__ = [
    "LoopPhase",
    "LoopStep",
    "PerceptionCognitionLoopPhase",
]
