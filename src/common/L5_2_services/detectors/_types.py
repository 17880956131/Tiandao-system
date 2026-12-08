# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class DetectorConfig:
    name: str
    stem_width: int
    widths: Tuple[float, float, float]
    depths: Tuple[int, int, int]
    neck_width: int
    num_classes: int = 80
    input_size: int = 640
    conf_thresh: float = 0.50
    nms_thresh: float = 0.45
    max_det: int = 100


@dataclass
class DetectorOutput:
    detections: List[Dict[str, Any]]
    features: Dict[str, np.ndarray]
    time_ms: float
    grid_info: Dict[str, Any]
