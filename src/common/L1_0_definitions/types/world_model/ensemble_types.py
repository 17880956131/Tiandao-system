# -*- coding: utf-8 -*-
"""集成器 — 类型定义（L1 定义层）

从 L4_1_models.components.integration.ensemble.integrator 下沉的纯数据类型，包含：
  - ModelType: 模型类型枚举
  - EnsembleResult: 集成结果
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Optional


from common.L1_0_definitions.types.integration_types import ModelType


@dataclass
class EnsembleResult:
    prediction: Any
    confidence: float
    energies: Optional[List[float]] = None
    individual_predictions: Optional[List[Any]] = None
    weights_used: Optional[List[float]] = None


# 域前缀别名 — 消除与 integration_types 的命名歧义
EnsembleModelType = ModelType
