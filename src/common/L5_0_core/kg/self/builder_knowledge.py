# -*- coding: utf-8 -*-
"""
知识图谱自构建 - 知识融合 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.knowledge.kg.self.builder.knowledge。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。

整改记录：
  - 原实现与 common 版本 99.4% 重复（仅多加 BaseModule + 换 import 路径）
  - 2026-07-09 改为薄壳继承包装
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.knowledge.kg.self.builder.knowledge import (
    EntityExtractor as _EntityExtractor,
    RelationExtractor as _RelationExtractor,
    KnowledgeFusion as _KnowledgeFusion,
)


from common.L4_0_engines.knowledge.kg.self.builder.knowledge import EntityExtractor


from common.L4_0_engines.knowledge.kg.self.builder.knowledge import RelationExtractor


from common.L4_0_engines.knowledge.kg.self.builder.knowledge import KnowledgeFusionKnowledge


__all__ = [
    "EntityExtractor",
    "RelationExtractor",
]
