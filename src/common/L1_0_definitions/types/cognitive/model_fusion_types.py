# -*- coding: utf-8 -*-
"""模型融合类型定义 — L1 定义层版本

从 L4_1_models.cognitive.optimization.model_fusion 下沉的纯类型:
  FusionStrategy (enum.Enum)
  FusionResult / ModelInfo (dataclass)

注: torch.Tensor 字段在 L1 用 Any 替代以避免硬依赖 torch。
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict


from common.L3_0_base.model_mgmt.management import ModelInfo


class FusionStrategy(Enum):
    WEIGHTED_SUM = "weighted_sum"
    ATTENTION_FUSION = "attention_fusion"
    CONCATENATION = "concatenation"
    KNOWLEDGE_DISTILLATION = "knowledge_distillation"
    DYNAMIC_WEIGHTING = "dynamic_weighting"
    ATTENTION = 'ATTENTION'
    TRANSFORMER = 'TRANSFORMER'


# 延迟导入 — 避免与 multimodal/fusion_types 的循环导入:
# fusion_types 顶层会 from ...model_fusion_types import FusionStrategy,
# 因此 FusionStrategy 必须先于本 import 完成定义。
from common.L1_0_definitions.types.multimodal.fusion_types import FusionResult


# 域前缀别名 — 消除与 multimodal/fusion_types 的命名歧义
ModelFusionResult = FusionResult
ModelFusionStrategy = FusionStrategy

__all__ = [
    "FusionResult",
    "ModelInfo",
    "FusionStrategy",
    "ModelFusionResult",
    "ModelFusionStrategy",
]
