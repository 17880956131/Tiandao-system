# -*- coding: utf-8 -*-
"""Transformer 实验验证类型定义 — 从 L4 下沉到 L1"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Tuple


class ExperimentType(Enum):
    BASELINE_A = "baseline_a"
    BASELINE_B = "baseline_b"
    BASELINE_C = "baseline_c"
    EXPERIMENT = "experiment"


@dataclass
class ExperimentConfig:
    """实验配置"""
    experiment_type: ExperimentType
    use_intent_head: bool = False
    use_reflection_bias: bool = False
    use_consciousness_gate: bool = False
    intent_weight: float = 0.1
    reflection_weight: float = 0.1


@dataclass
class ValidationSample:
    """验证样本"""
    premise: str
    hypothesis: str
    label: int
    causal_pairs: List[Tuple[int, int]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    """实验结果"""
    experiment_type: ExperimentType
    dataset_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    inference_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)
