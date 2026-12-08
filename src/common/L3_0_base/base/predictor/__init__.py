# -*- coding: utf-8 -*-
"""
预测器基类模块

统一出口：所有分支预测器、状态离散化器、BTB 都从此处导入。
遵循金字塔沉积：base.py在上，variants/在下。

v2.0: 新增配置驱动变体工厂
"""
from .base import (
    BaseBranchPredictor,
    BaseStateDiscretizer,
    BaseBranchTargetBuffer,
)
from .bridge import CognitivePredictionBridge

# ── 变体工厂 (v2.0 配置驱动) ──
from .factory import (
    get_predictor_factory,
    create_predictor,
    get_predictor_class,
    list_predictor_variants,
)

__all__ = [
    'BaseBranchPredictor',
    'BaseStateDiscretizer',
    'BaseBranchTargetBuffer',
    'CognitivePredictionBridge',
    'get_predictor_factory',
    'create_predictor',
    'get_predictor_class',
    'list_predictor_variants',
]
