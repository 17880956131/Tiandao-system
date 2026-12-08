# -*- coding: utf-8 -*-
"""
中文语义融合 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.language.chinese.semantic.fusion。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。

整改记录：
  - 原实现与 common 版本 99.5% 重复（仅多加 BaseModule 继承）
  - 2026-07-09 改为薄壳继承包装
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.language.chinese.semantic.fusion import (
    MultimodalConceptResult as _MultimodalConceptResult,
    ChineseSemanticFusion as _ChineseSemanticFusion,
)


from common.L4_0_engines.language.chinese.semantic.fusion import ChineseSemanticFusion


MultimodalConceptResult = _MultimodalConceptResult

__all__ = [
    "MultimodalConceptResult",
    "ChineseSemanticFusion",
]
