# -*- coding: utf-8 -*-
"""
runtime_self_validator_comparator — 存根文件
"""

from common.L5_2_services.runtime_validator.comparator import OutputComparator  # noqa: F401  # [修复 2026-08-17 代码内部死引用专项] OutputComparator 真实定义在 L5 comparator，L3 base 仅提供 OutputComparatorBase

__all__ = [
    "OutputComparator",
]
