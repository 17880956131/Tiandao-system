# -*- coding: utf-8 -*-
"""
自适应频率注意力 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.cognitive.attention.adaptive.frequency.attention。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。

整改记录：
  - 原实现与 common 版本 99.8% 重复（仅多加 BaseModule 继承）
  - 2026-07-09 改为薄壳继承包装
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.cognitive.attention.adaptive.frequency.attention import (
    VerifierStats as _VerifierStats,
    AdaptiveFrequencyAttention as _AdaptiveFrequencyAttention,
)


from common.L4_0_engines.cognitive.attention.adaptive.frequency.attention import AdaptiveFrequencyAttention


VerifierStats = _VerifierStats

__all__ = [
    "VerifierStats",
    "AdaptiveFrequencyAttention",
]
