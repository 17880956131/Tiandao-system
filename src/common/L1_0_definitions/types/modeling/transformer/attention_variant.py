# -*- coding: utf-8 -*-
from enum import Enum


class AttentionVariant(Enum):
    FOUR_HEAD = "four_head"
    ENHANCED = "enhanced"
    OPTIMIZED = "optimized"
    LINEAR = "linear"
    SPARSE = "sparse"


__all__ = ['AttentionVariant']
