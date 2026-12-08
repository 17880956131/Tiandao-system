# -*- coding: utf-8 -*-
"""验证器基类 — L3 层统一接口"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule


class RuntimeValidatorBase(BaseModule):
    """Runtime Validator 基类"""

    def __init__(self, name: str = "RuntimeValidator"):
        super().__init__(name=name)


class OutputComparatorBase(ABC):
    """输出比较器抽象基类 — L3 权威接口

    2026-07-31 P1-2 fix: 从 L5 comparator.py 下沉到 L3，
    打破 L3↔L5 循环依赖。L5 的 OutputComparator 继承此类。
    """

    def __init__(
        self,
        cos_threshold: float = 0.95,
        l2_threshold: float = 0.1,
        max_abs_threshold: float = 0.01,
        elem_pct_threshold: float = 0.05,
    ):
        self.cos_threshold = cos_threshold
        self.l2_threshold = l2_threshold
        self.max_abs_threshold = max_abs_threshold
        self.elem_pct_threshold = elem_pct_threshold

    @abstractmethod
    def compare(self, prod: Any, test: Any, golden: Any = None) -> Any:
        """比较两个输出，返回 DiffReport"""
        ...


__all__ = ["RuntimeValidatorBase", "OutputComparatorBase", "get_output_comparator"]


def get_output_comparator():
    """懒加载 OutputComparator（打破 L3↔L5 循环依赖）"""
    from common.L5_2_services.runtime_validator.comparator import OutputComparator
    return OutputComparator