# -*- coding: utf-8 -*-
"""天道微型训练工具集 - 训练循环"""
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from common.L2_0_tools.micro_utils import (
    CosineWarmupScheduler,
    ParamGroupOptimizer,
    MixedPrecisionWrapper
)


from common.L3_0_base import BaseModule, UnifiedTrainingLoop
from common.L2_0_tools.micro_utils import MicroBenchTrainer


# 全局实例
_default_trainer: Optional[MicroBenchTrainer] = None


def get_micro_trainer() -> MicroBenchTrainer:
    global _default_trainer
    if _default_trainer is None:
        _default_trainer = MicroBenchTrainer()
    return _default_trainer


__all__ = ["MicroBenchTrainer", "get_micro_trainer"]
