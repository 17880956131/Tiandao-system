# -*- coding: utf-8 -*-
"""
预测器变体实现

所有变体都继承自 predictor.base 中的基类。
新增变体只需在这里加文件，不需要改上层 __init__.py。
"""
from .markov import MarkovStatePredictor
from .gshare import GSharePredictor
from .tournament import (
    TournamentPredictor,
    BranchTargetBuffer,
    SpeculativeExecutionEngine,
)
from .discretizer import (
    VectorQuantizedDiscretizer,
    RandomProjectionDiscretizer,
)

__all__ = [
    'MarkovStatePredictor',
    'GSharePredictor',
    'TournamentPredictor',
    'BranchTargetBuffer',
    'SpeculativeExecutionEngine',
    'VectorQuantizedDiscretizer',
    'RandomProjectionDiscretizer',
]
