# -*- coding: utf-8 -*-
"""
TiangongPonytailFilter — 天工精简过滤器 薄壳重导出

正本: common/L4_0_engines/desktop/tiangong/ponytail/filter.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 98.1% 重复 L4 版本，改为重导出
"""
from common.L4_0_engines.desktop.task_builder.ponytail.filter import (
    PonytailIntensity,
    PonytailFilterResult,
    TiangongPonytailFilter,
    PONYTAIL_RULE_PROMPT,
    PONYTAIL_RULE_ULTRA,
    PONYTAIL_RULE_LITE,
)

__all__ = [
    "PonytailIntensity",
    "PonytailFilterResult",
    "TiangongPonytailFilter",
    "PONYTAIL_RULE_PROMPT",
    "PONYTAIL_RULE_ULTRA",
    "PONYTAIL_RULE_LITE",
]
