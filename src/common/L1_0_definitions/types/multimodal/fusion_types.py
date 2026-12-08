# -*- coding: utf-8 -*-
"""多模态融合 — 类型定义（L1 定义层）

从 L4_1_models.multimodal 下沉的纯数据类型，包含：
  - ModalityType: 模态类型枚举
  - ModalityData: 模态数据
  - FusionResult: 融合结果
  - FusionStrategy: 融合策略枚举
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional


from common.L1_0_definitions.types.multimodal_types import ModalityType


@dataclass
class ModalityData:
    modality_type: ModalityType
    data: Any
    confidence: float = 1.0
    timestamp: float = 0.0
    metadata: Optional[Dict[str, Any]] = None
    features: 'Any' = None
    modality: 'Any' = None
    weight: 'Any' = None


@dataclass
class FusionResult:
    fused_features: Any
    modality_weights: Dict[ModalityType, float]
    confidence: float
    timestamp: float
    metadata: Dict[str, Any]
    confidence_scores: 'Any' = None
    fusion_weights: 'Any' = None
    processing_time: 'Any' = None
    attention_weights: 'Any' = None
    modality_contributions: 'Any' = None


from common.L1_0_definitions.types.cognitive.model_fusion_types import FusionStrategy


# 域前缀别名 — 消除与 cognitive/model_fusion_types 的命名歧义
MultimodalFusionResult = FusionResult
MultimodalFusionStrategy = FusionStrategy


__all__ = [
    "ModalityType",
    "ModalityData",
    "FusionResult",
    "FusionStrategy",
    "MultimodalFusionResult",
    "MultimodalFusionStrategy",
]
