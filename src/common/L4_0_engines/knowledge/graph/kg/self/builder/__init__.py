# -*- coding: utf-8 -*-
"""知识图谱自构建与演化引擎 — 统一入口（re-export壳）

设计目标:
    - 不依赖外部的重型 NLP 模型，优先使用规则+词表+模式匹配
    - 兼容现有 KnowledgeGraph 接口，同时扩展 SQLite 持久化
    - 每个实体保存嵌入向量，与认知矩阵对齐
    - 支持增量更新、置信度累积、冲突检测、概念合并

模块结构:
    - kg_self_builder_types: 类型定义 (RelationType, KGEntity, KGRelation)
    - kg_self_builder_storage: SQLite存储层 (KGStorage)
    - kg_self_builder_knowledge: 知识融合 (EntityExtractor, RelationExtractor, KnowledgeFusion)
    - kg_self_builder_builder: 构建器核心 (KGSelfBuilder)

修复记录:
  - 2026-07-09: 将 knowledge 相关符号改为懒加载，避免与 knowledge.kg.self.builder.knowledge
    形成循环依赖（knowledge.py 导入 storage 时触发本 __init__.py，本 __init__.py 又导入 knowledge）
"""
from __future__ import annotations

__all__ = [
    "RelationType",
    "KGEntity",
    "KGRelation",
    "KGStorage",
    "EntityExtractor",
    "RelationExtractor",
    "KnowledgeFusion",
    "KGSelfBuilder",
    "demo_kg_builder",
]

from common.L1_0_definitions.types.kg.self.builder_types import (
    KGEntity,
    KGRelation,
    RelationType,
)
from common.L4_0_engines.knowledge.graph.kg.self.builder.storage import KGStorage
from common.L4_0_engines.knowledge.graph.kg.self.builder_builder import (
    KGSelfBuilder,
    demo_kg_builder,
)

_LAZY_KNOWLEDGE = {
    "EntityExtractor": "common.L4_0_engines.knowledge.kg.self.builder.knowledge",
    "RelationExtractor": "common.L4_0_engines.knowledge.kg.self.builder.knowledge",
    "KnowledgeFusion": "common.L4_0_engines.knowledge.kg.self.builder.knowledge",
}


def __getattr__(name: str):
    if name in _LAZY_KNOWLEDGE:
        import importlib
        mod = importlib.import_module(_LAZY_KNOWLEDGE[name])
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
