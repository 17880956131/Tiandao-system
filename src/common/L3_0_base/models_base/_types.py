from typing import Any  # p1-cleanup auto
# -*- coding: utf-8 -*-
from dataclasses import dataclass
from enum import Enum


from common.L1_0_definitions.types.self.evolving.types import HardwareProfile


class DimensionTaskType(Enum):
    NLU = "nlu"
    CV = "cv"
    RL = "rl"
    GENERATION = "generation"
    CLASSIFICATION = "classification"


@dataclass
class DimensionConfig:
    d_model: int = 512
    d_k: int = 64
    d_v: int = 64
    num_heads: int = 8
    num_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 512
    vocab_size: int = 50000

    intent_head_dim: int = 64
    intent_weight_min: float = 0.05
    intent_weight_max: float = 0.7
    intent_weight_default: float = 0.3

    batch_size: int = 16
    hardware_multiplier: float = 1.0
    input_dim: 'Any' = None
    output_dim: 'Any' = None
