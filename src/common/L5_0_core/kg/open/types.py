# -*- coding: utf-8 -*-
"""KG开放生成器类型定义 — re-export 桥接

类型已下沉到 L1_0_definitions.types.kg.open.types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from __future__ import annotations

from common.L1_0_definitions.types.kg.open.types import (
    CanonicalRelation,
    ExtractedFragment,
    CanonicalizedTriple,
    GenerateSession,
)

__all__ = [
    "CanonicalRelation",
    "ExtractedFragment",
    "CanonicalizedTriple",
    "GenerateSession",
]
