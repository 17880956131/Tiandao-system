# -*- coding: utf-8 -*-
from enum import Enum


class WeightBalancingStrategy(Enum):
    FIXED = "fixed"
    DYNAMIC = "dynamic"
    TASK_AWARE = "task_aware"
    HYBRID = "hybrid"


__all__ = ['WeightBalancingStrategy']
