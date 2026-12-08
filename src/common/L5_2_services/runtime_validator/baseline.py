"""
GoldenBaselineStore — 黄金基线存储 薄壳

正本: common/L3_0_base/runtime/self/validator/baseline.py
L5 扩展: 添加 BaseModule 生命周期

整改记录:
  - 2026-07-09: 99.5% 重复 L3 版本，改为薄壳继承
"""
from typing import Optional

from common.L3_0_base import BaseModule
from common.L3_0_base.runtime.self.validator.baseline import (
    GoldenBaselineStore as _GoldenBaselineStore,
)


from common.L3_0_base.runtime.self.validator.baseline import GoldenBaselineStore


_golden_store: Optional[GoldenBaselineStore] = None


def get_golden_store() -> GoldenBaselineStore:
    global _golden_store
    if _golden_store is None:
        _golden_store = GoldenBaselineStore()
    return _golden_store


__all__ = [
    "GoldenBaselineStore",
    "get_golden_store",
]
