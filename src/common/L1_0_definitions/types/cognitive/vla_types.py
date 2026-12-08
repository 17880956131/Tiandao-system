# -*- coding: utf-8 -*-
"""VLA 核心 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.vla.core 下沉的纯数据类型，包含：
  - ReasoningResult: 推理结果
  - VLAFeatures: VLA 特征
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List


from common.L1_0_definitions.types.pipelines.spatial_reasoning_types import ReasoningResult


@dataclass
class VLAFeatures:
    visual: Any
    language: Any
    action: Any
    fused: Any


# 域前缀别名 — 消除与 pipelines/spatial_reasoning_types 的命名歧义
VlaReasoningResult = ReasoningResult
