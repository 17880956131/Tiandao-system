# -*- coding: utf-8 -*-
"""深度学习引擎 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.deep.learning.engine 下沉的纯数据类型，包含：
  - InferenceCache: 推理缓存
  - TrainRecord: 训练记录
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


from common.L2_0_tools.inference.cache import InferenceCache


@dataclass
class TrainRecord:
    model_name: str
    loss: float
    grad_norm: float
    lr: float
    step: int
    timestamp: float = 0.0
