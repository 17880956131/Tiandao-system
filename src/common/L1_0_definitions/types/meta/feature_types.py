# -*- coding: utf-8 -*-
"""元学习类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


from common.L3_0_base.models_cognitive.slice.feature import FeatureSlice


@dataclass
class FeatureState:
    timestamp: float = 0.0
    feature_vector: Any = None
    gradient: Any = None
    importance: float = 0.0
    variance: float = 0.0


@dataclass
class DimensionExpansionEvent:
    event_id: str = ""
    timestamp: float = 0.0
    parent_feature: str = ""
    new_dimensions: List[str] = field(default_factory=list)
    expansion_reason: str = ""
    confidence: float = 0.0


@dataclass
class ConceptMaturationState:
    concept_id: str = ""
    name: str = ""
    maturation_level: float = 0.0
    stability_score: float = 0.0
    last_updated: float = 0.0
    dependencies: List[str] = field(default_factory=list)


@dataclass
class WeightSlice:
    slice_id: str = ""
    layer_name: str = ""
    timestamp: float = 0.0
    weights: Any = None
    gradients: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FeatureGradientTrajectory:
    feature_name: str = ""
    timestamps: List[float] = field(default_factory=list)
    gradients: List[Any] = field(default_factory=list)
    gradient_magnitudes: List[float] = field(default_factory=list)
    gradient_directions: List[Any] = field(default_factory=list)
    velocity: List[float] = field(default_factory=list)
    acceleration: List[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'feature_name': self.feature_name,
            'timestamps': self.timestamps,
            'gradient_magnitudes': self.gradient_magnitudes,
        }


@dataclass
class MetaLearnedState:
    snapshot_id: str = ""
    timestamp: float = 0.0
    meta_gradient: Any = None
    adaptation_score: float = 0.0
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


__all__ = [
    "FeatureSlice",
    "FeatureState",
    "DimensionExpansionEvent",
    "ConceptMaturationState",
    "WeightSlice",
    "FeatureGradientTrajectory",
    "MetaLearnedState",
]