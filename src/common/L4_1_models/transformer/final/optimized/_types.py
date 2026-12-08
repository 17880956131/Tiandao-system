# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict

from common.L1_0_definitions.types.modeling.transformer.weight.balancing.strategy import (
    WeightBalancingStrategy,
)


from common.L1_0_definitions.types.modeling.transformer.intent_attention_types import IntentLossType  # [P1-cleanup] 去重: 从 canonical 位置导入
from common.L1_0_definitions.types.modeling.transformer.intent_attention_types import IntentTrainingConfig  # P1-2 fix: 从 L1 re-export


@dataclass
class WeightBalancingConfig:
    strategy: WeightBalancingStrategy = WeightBalancingStrategy.HYBRID
    base_intent_weight: float = 0.3
    base_content_weight: float = 0.7
    min_intent_weight: float = 0.1
    max_intent_weight: float = 0.7
    task_type_boost: Dict[str, float] = field(default_factory=dict)
