# -*- coding: utf-8 -*-
"""
概念体系 ↔ 知识图谱 协作接口（KG 类型整合 2026-08-30）

明确两者的分工和转换关系：
- 概念体系（concept/）：树结构，思维导图式，IS_A/PART_OF 层级分类，适合"分类标签"
- 知识图谱（kg/）：图结构，任意关系类型，可推理，适合"实体关系网络"

协作模式：
1. 概念作为知识图谱实体的"类型标签"（concept → KG entity_type）
2. 知识图谱为概念提供"跨分类关联"（KG relations → concept cross-links）
3. 从知识图谱的 IS_A/PART_OF 关系构建概念层级树（KG → concept hierarchy）
4. 从概念层级树生成知识图谱的基础三元组（concept → KG triples）
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from common.L1_0_definitions.types.kg.relation_types import KGRelationType
from common.L1_0_definitions.types.kg.self.builder_types import KGEntity, KGRelation


class ConceptKGBridge:
    """概念体系 ↔ 知识图谱 协作桥接器

    提供两者之间的转换和协作接口，明确分工边界。
    """

    # 概念层级使用的关系类型（树结构）
    HIERARCHICAL_RELATIONS = {
        KGRelationType.IS_A,
        KGRelationType.SUBCLASS_OF,
        KGRelationType.PART_OF,
    }

    # 跨概念关联使用的关系类型（图结构，非层级）
    CROSS_CONCEPT_RELATIONS = {
        KGRelationType.CAUSES,
        KGRelationType.USED_FOR,
        KGRelationType.SYNONYM,
        KGRelationType.OPPOSITE,
        KGRelationType.RELATED_TO,
        KGRelationType.PRODUCES,
        KGRelationType.CONSUMES,
        KGRelationType.PRECEDES,
    }

    @staticmethod
    def concept_to_kg_entity(concept_name: str,
                              concept_type: str = "concept",
                              parent: Optional[str] = None,
                              attributes: Optional[Dict[str, Any]] = None
                              ) -> KGEntity:
        """将概念标签转换为知识图谱实体

        概念作为知识图谱中的一个实体，entity_type 标记为 "concept"。

        Args:
            concept_name: 概念名称
            concept_type: 概念类型（如 "category", "tag", "label"）
            parent: 父概念（用于构建层级）
            attributes: 概念属性

        Returns:
            KGEntity: 知识图谱实体
        """
        entity_id = f"concept:{concept_name}"
        attrs = attributes or {}
        attrs["concept_type"] = concept_type
        if parent:
            attrs["parent_concept"] = parent
        return KGEntity(
            id=entity_id,
            name=concept_name,
            entity_type="concept",
            attributes=attrs,
            source="concept_system",
        )

    @staticmethod
    def kg_entity_to_concept(entity: KGEntity) -> Optional[Dict[str, Any]]:
        """将知识图谱实体转换为概念标签（仅当实体类型为 concept 时）

        Args:
            entity: 知识图谱实体

        Returns:
            概念信息字典，或 None（非概念实体）
        """
        if entity.entity_type != "concept":
            return None
        return {
            "name": entity.name,
            "concept_type": entity.attributes.get("concept_type", "concept"),
            "parent": entity.attributes.get("parent_concept"),
            "attributes": {k: v for k, v in entity.attributes.items()
                           if k not in ("concept_type", "parent_concept")},
        }

    @staticmethod
    def build_concept_hierarchy(entities: List[KGEntity],
                                 relations: List[KGRelation]
                                 ) -> Dict[str, List[str]]:
        """从知识图谱的 IS_A/PART_OF 关系构建概念层级树

        只使用层级关系（IS_A/SUBCLASS_OF/PART_OF），构建树结构。
        这是"知识图谱 → 概念体系"的核心转换。

        Args:
            entities: 知识图谱实体列表
            relations: 知识图谱关系列表

        Returns:
            概念层级字典 {parent: [children]}
        """
        hierarchy: Dict[str, List[str]] = {}
        entity_names = {e.id: e.name for e in entities}

        for rel in relations:
            try:
                rel_type = KGRelationType(rel.predicate)
            except ValueError:
                continue
            if rel_type in ConceptKGBridge.HIERARCHICAL_RELATIONS:
                parent = rel.subject
                child = rel.object
                if parent not in hierarchy:
                    hierarchy[parent] = []
                if child not in hierarchy[parent]:
                    hierarchy[parent].append(child)

        return hierarchy

    @staticmethod
    def extract_cross_concept_relations(relations: List[KGRelation]
                                         ) -> List[Tuple[str, str, str]]:
        """从知识图谱中提取跨概念分类的关联关系

        只使用非层级关系（CAUSES/USED_FOR/SYNONYM/OPPOSITE 等），
        这些关系无法用概念层级树表达，需要知识图图谱的图结构。

        Args:
            relations: 知识图谱关系列表

        Returns:
            跨概念关联列表 [(subject, predicate, object)]
        """
        cross_relations = []
        for rel in relations:
            try:
                rel_type = KGRelationType(rel.predicate)
            except ValueError:
                continue
            if rel_type in ConceptKGBridge.CROSS_CONCEPT_RELATIONS:
                cross_relations.append((rel.subject, rel.predicate, rel.object))
        return cross_relations

    @staticmethod
    def concept_hierarchy_to_triples(hierarchy: Dict[str, List[str]],
                                      relation_type: KGRelationType = KGRelationType.IS_A
                                      ) -> List[KGRelation]:
        """从概念层级树生成知识图谱的基础三元组

        这是"概念体系 → 知识图谱"的核心转换。

        Args:
            hierarchy: 概念层级字典 {parent: [children]}
            relation_type: 层级关系类型（默认 IS_A）

        Returns:
            知识图谱关系列表
        """
        triples = []
        for parent, children in hierarchy.items():
            for child in children:
                triples.append(KGRelation(
                    subject=child,
                    predicate=relation_type.value,
                    object=parent,
                    source="concept_hierarchy",
                ))
        return triples

    @staticmethod
    def get_relation_category(relation_type: KGRelationType) -> str:
        """判断关系类型属于"层级（概念体系）"还是"跨概念（知识图谱）"

        Args:
            relation_type: 关系类型

        Returns:
            "hierarchical"（层级，概念体系适用）或 "cross_concept"（跨概念，知识图谱适用）
        """
        if relation_type in ConceptKGBridge.HIERARCHICAL_RELATIONS:
            return "hierarchical"
        return "cross_concept"


__all__ = ["ConceptKGBridge"]
