# -*- coding: utf-8 -*-
from dataclasses import dataclass
from enum import Enum


class QualityTier(str, Enum):
    LOW = "low"
    STANDARD = "standard"
    HIGH = "high"


@dataclass
class QualityPreset:
    tier: QualityTier
    yolo_conf_threshold: float
    force_precision_N: float
    cognitive_interval_ms: int
    inference_resolution: int
    verification_threshold: float
    max_corrections: int
    sensor_poll_ms: int
    description: str = ""
