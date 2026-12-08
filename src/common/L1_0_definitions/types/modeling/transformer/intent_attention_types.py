# -*- coding: utf-8 -*-
"""意图注意力 — 类型定义（L1 定义层）

从 L4_1_models.transformer.archive.optimized.four.head.attention 下沉的纯数据类型，包含：
  - IntentLossType: 意图损失类型枚举
  - IntentTrainingConfig: 意图训练配置
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class IntentLossType(Enum):
    CONTRASTIVE = "contrastive"
    TRIPLET = "triplet"
    SIMILARITY = "similarity"


# P1-2 fix: IntentTrainingConfig 下沉至 L1，消除 L1↔L4 循环导入
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class IntentTrainingConfig:
    loss_type: IntentLossType = IntentLossType.CONTRASTIVE
    temperature: float = 0.05
    margin: float = 0.5
    lambda_intent: float = 0.5
    intent_init_scale: float = 0.01
    use_entropy: bool = True
