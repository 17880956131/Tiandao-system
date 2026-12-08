# -*- coding: utf-8 -*-
"""视觉认知管道类型定义 — 从 L4 下沉到 L1"""

from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np


@dataclass
class SemanticFeature:
    label: str
    confidence: float
    position: tuple
    spatial_importance: float
    semantic_vector: np.ndarray


from common.L4_0_engines.cognitive.integrations.bridges.concept.wave import WaveValue


@dataclass
class SpikeSequence:
    spikes: np.ndarray
    neuron_count: int
    time_steps: int


from common.L4_0_engines.cognitive.integrations.variants._types import VisualCognitiveState
