# -*- coding: utf-8 -*-
"""
统一知识图谱关系类型枚举（KG 类型整合 2026-08-30）

解决问题：原项目中存在两套几乎重复的关系类型枚举：
- kg/open/types.py 的 CanonicalRelation（13个值）
- kg/self/builder_types.py 的 RelationType（17个值，11个重复）

本文件统一为 KGRelationType，包含两者的所有值（共20个），
原 CanonicalRelation 和 RelationType 均作为别名保留，向后兼容。

关系类型分类：
- 层级关系：IS_A, PART_OF, SUBCLASS_OF
- 属性关系：HAS_ATTRIBUTE, HAS_PROPERTY, MEASURED_BY
- 因果关系：CAUSES, PRECEDES, PRODUCES, CONSUMES
- 功能关系：USED_FOR, CAPABLE_OF
- 空间关系：LOCATED_IN
- 语义关系：SYNONYM, OPPOSITE, RELATED_TO, DESCRIPTION, NAME
- 元数据关系：SOURCE_TYPES, TARGET_TYPES, DISCOVERED_BY
"""
from __future__ import annotations

from enum import Enum


class KGRelationType(Enum):
    """统一知识图谱关系类型枚举（权威定义）

    整合自 CanonicalRelation 和 RelationType，包含所有值。
    所有新增关系类型应在此处定义，禁止再创建并行枚举。
    """
    # 层级关系
    IS_A = "is_a"
    SUBCLASS_OF = "subclass_of"
    PART_OF = "part_of"

    # 属性关系
    HAS_ATTRIBUTE = "has_attribute"
    HAS_PROPERTY = "has_property"
    MEASURED_BY = "measured_by"

    # 因果关系
    CAUSES = "causes"
    PRECEDES = "precedes"
    PRODUCES = "produces"
    CONSUMES = "consumes"

    # 功能关系
    USED_FOR = "used_for"
    CAPABLE_OF = "capable_of"

    # 空间关系
    LOCATED_IN = "located_in"

    # 语义关系
    SYNONYM = "synonym"
    OPPOSITE = "opposite"
    RELATED_TO = "related_to"
    DESCRIPTION = "description"
    NAME = "name"

    # 元数据关系
    SOURCE_TYPES = "source_types"
    TARGET_TYPES = "target_types"
    DISCOVERED_BY = "discovered_by"

    @classmethod
    def from_string(cls, value: str) -> "KGRelationType":
        """从字符串安全转换，未知值返回 RELATED_TO"""
        try:
            return cls(value)
        except ValueError:
            return cls.RELATED_TO

    @classmethod
    def all_values(cls) -> list:
        """返回所有关系类型的字符串值列表"""
        return [m.value for m in cls]

    @classmethod
    def hierarchical(cls) -> list:
        """层级关系类型（树结构，思维导图式）"""
        return [cls.IS_A, cls.SUBCLASS_OF, cls.PART_OF]

    @classmethod
    def semantic(cls) -> list:
        """语义关系类型（图结构，知识图谱式）"""
        return [cls.SYNONYM, cls.OPPOSITE, cls.RELATED_TO,
                cls.CAUSES, cls.USED_FOR, cls.PRODUCES, cls.CONSUMES]


# 向后兼容别名 — 原 CanonicalRelation 和 RelationType 均指向统一枚举
CanonicalRelation = KGRelationType
RelationType = KGRelationType
KgRelationType = KGRelationType  # kg/self/builder_types.py 中已有的别名

__all__ = [
    "KGRelationType",
    "CanonicalRelation",  # 向后兼容
    "RelationType",       # 向后兼容
    "KgRelationType",     # 向后兼容
]
