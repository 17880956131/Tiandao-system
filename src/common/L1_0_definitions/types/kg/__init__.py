# -*- coding: utf-8 -*-
"""
知识图谱类型统一导出（KG 类型整合 2026-08-30）

分工说明：
- kg/：知识图谱核心类型（实体、关系、三元组、生成会话）— 图结构，可推理
- concept/：概念标签体系（分类、层级、标签）— 树结构，可分类
- knowledge_graph/：知识图谱的执行/探索/安全（篡改检测）— 应用层

统一关系类型枚举：KGRelationType（权威定义在 kg/relation_types.py）
原 CanonicalRelation 和 RelationType 均为别名，向后兼容。
"""

# 统一关系类型枚举（权威定义）
from common.L1_0_definitions.types.kg.relation_types import (
    KGRelationType,
    CanonicalRelation,  # 向后兼容
    RelationType,       # 向后兼容
    KgRelationType,     # 向后兼容
)

# 开放知识图谱生成器类型
from common.L1_0_definitions.types.kg.open.types import (
    ExtractedFragment,
    CanonicalizedTriple,
    GenerateSession,
)

# 自构建知识图谱类型
from common.L1_0_definitions.types.kg.self.builder_types import (
    KGEntity,
    KGRelation,
)

# 概念体系 ↔ 知识图谱 协作桥接器
from common.L1_0_definitions.types.kg.concept_kg_bridge import ConceptKGBridge

__all__ = [
    # 统一关系类型
    "KGRelationType",
    "CanonicalRelation",
    "RelationType",
    "KgRelationType",
    # 开放生成器
    "ExtractedFragment",
    "CanonicalizedTriple",
    "GenerateSession",
    # 自构建
    "KGEntity",
    "KGRelation",
    # 协作桥接
    "ConceptKGBridge",
]
