# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any  # p1-cleanup auto
from enum import Enum
from dataclasses import dataclass, field


from common.L1_0_definitions.types.cognitive.perception_loop.unified.perception.loop.types import LoopPhase


@dataclass
class LoopStep:
    """Mano-P 单步执行记录"""
    phase: LoopPhase
    thought: str = ""       # Think: 分析结果
    action: str = ""        # Act: 执行的动作
    before_state: dict = field(default_factory=dict)
    after_state: dict = field(default_factory=dict)
    verification_passed: bool = False
    correction: str = ""
    confidence: float = 0.0
    duration_ms: float = 0.0
    input_shape: 'Any' = None
    latency_ms: 'Any' = None
    metadata: 'Any' = None
    output_shape: 'Any' = None
    tick: 'Any' = None
    timestamp: 'Any' = None


class QuantGranularity(Enum):
    """Mano-P Cider 量化粒度"""
    PER_CHANNEL = "per_channel"  # 最快 (1.8x prefill), 精度略低
    PER_GROUP_128 = "gs128"      # 中等 (1.5x prefill), 中等精度
    PER_GROUP_64 = "gs64"        # 较高精度 (1.3x prefill)


@dataclass
class EdgeQuantConfig:
    """Mano-P Cider 量化配置"""
    weight_bits: int = 8           # 权重量化位宽 (W8/W4)
    activation_bits: int = 8       # 激活量化位宽 (A8/A16)
    granularity: QuantGranularity = QuantGranularity.PER_GROUP_128
    symmetric: bool = True         # 对称量化
