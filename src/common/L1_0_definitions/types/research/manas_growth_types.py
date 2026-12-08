# -*- coding: utf-8 -*-
"""Manas 生长策略 — 类型定义（L1 定义层）

从 L4_0_engines.research.manas.growth.policy 下沉的纯数据类型，包含：
  - GrowthPolicyConfig: 生长策略配置
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GrowthPolicyConfig:
    novelty_threshold: float = 0.5
    loss_threshold: float = 0.3
    activation_threshold: int = 3
    max_growth_per_step: int = 3
    min_neuron_importance: float = 0.1
    chunk_neurons_enabled: bool = False
    chunk_size_words: int = 100
    protect_frequent_neurons: bool = True
    protection_threshold: int = 5
