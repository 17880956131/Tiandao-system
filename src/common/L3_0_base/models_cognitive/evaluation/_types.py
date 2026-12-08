# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import Any, Dict
from enum import Enum


class EvaluationState(Enum):
    IDLE = "idle"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class EvaluationMetrics:
    file_data_quality: float = 0.0
    learning_speed: float = 0.0
    learning_efficiency: float = 0.0
    state_weight_parameter: float = 1.0
    intelligent_level: float = 0.0
    timestamp: float = 0.0
    metadata: Dict[str, Any] = None
    adaptation_score: 'Any' = None
    creativity_score: 'Any' = None
    dimension_metrics: 'Any' = None
    generalization_score: 'Any' = None
    reasoning_score: 'Any' = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
