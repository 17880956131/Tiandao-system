# -*- coding: utf-8 -*-
"""
PhysicalDataTrainer 类型定义子模块

包含：
  - TrainStepMetrics: 单步训练指标
  - TrainerReport: 训练报告汇总
  - text_to_feature: 文本→固定维度特征向量
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class TrainStepMetrics:
    timestamp: str
    step: int
    loss: float
    accuracy: float
    cycle_consistency: float
    forward_score: float
    backward_score: float
    dataset_name: str
    sensory_source: str
    sample_count: int = 0
    model_recon_loss: float = 0.0
    model_latent_norm: float = 0.0
    model_trained: bool = False


@dataclass
class TrainerReport:
    start_time: str
    end_time: Optional[str] = None
    total_steps: int = 0
    total_samples: int = 0
    avg_loss: float = 0.0
    avg_consistency: float = 0.0
    best_consistency: float = 0.0
    dataset_counts: Dict[str, int] = field(default_factory=dict)
    sensory_counts: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 特征编码
# ---------------------------------------------------------------------------

def text_to_feature(text: str, dim: int = 128) -> np.ndarray:
    """文本 → 简单哈希特征向量（不依赖外部 embedding 库）。"""
    vec = np.zeros(dim, dtype=np.float32)
    if not text:
        return vec
    tokens = text.lower().split()
    for idx, token in enumerate(tokens):
        h = 0
        for ch in token:
            h = (h * 131 + ord(ch)) % 2147483647
        pos = h % dim
        vec[pos] += 1.0 / (1.0 + 0.1 * idx)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec
