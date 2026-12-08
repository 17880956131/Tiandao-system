# -*- coding: utf-8 -*-
"""实时摄像头演示类型定义 — L1 定义层版本"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

Frame = np.ndarray
FlowPair = Tuple[np.ndarray, np.ndarray]
ShapeList = List[Dict[str, Any]]
PerfDict = Dict[str, Any]

ATTENTION_MODES = [
    "motion",
    "face",
    "text",
    "object",
    "saliency",
    "center_bias",
]

UNDERSTANDING_WEIGHTS = {
    "recognition": 0.25,
    "prediction": 0.2,
    "memory": 0.2,
    "attention": 0.15,
    "language": 0.1,
    "emotion": 0.1,
}

__all__ = [
    "Frame",
    "FlowPair",
    "ShapeList",
    "PerfDict",
    "ATTENTION_MODES",
    "UNDERSTANDING_WEIGHTS",
]
