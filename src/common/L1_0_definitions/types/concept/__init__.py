# -*- coding: utf-8 -*-
"""
概念体系类型统一导出（KG 类型整合 2026-08-30）

分工说明：
- concept/：概念标签体系（分类、层级、标签）— 树结构，思维导图式，可分类
- kg/：知识图谱核心类型（实体、关系、三元组）— 图结构，可推理
- knowledge_graph/：知识图谱的执行/探索/安全 — 应用层

概念体系与知识图谱的协作：
- 概念体系提供"分类标签树"（IS_A/PART_OF 层级关系）
- 知识图谱提供"实体关系网络"（任意关系类型，可推理）
- 概念可以作为知识图谱实体的"类型标签"
- 知识图谱可以为概念提供"跨分类关联"
"""

from common.L1_0_definitions.types.concept.label_types import (
    ConceptLabels,
    LearningEpisode,
    ConceptLabelEpisode,
)

__all__ = [
    "ConceptLabels",
    "LearningEpisode",
    "ConceptLabelEpisode",
]
