# -*- coding: utf-8 -*-
"""知识图谱基类 — 统一图结构/实体/关系/推理等知识图谱接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一 7+ 知识图谱实现的共同接口
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base.base.module.module import BaseModule


class BaseKnowledgeGraph(BaseModule):
    """知识图谱基类

    所有具体知识图谱（关系图/概念图/事件图等）应继承此类，
    并实现抽象方法 `add_entity`, `add_relation`, `query`。
    不同方向的差异通过 `kg_type` 配置区分，禁止为每种图谱类型创建独立基类（规则 J）。

    用法:
        class ConceptGraph(BaseKnowledgeGraph):
            def __init__(self):
                super().__init__(kg_type="concept")

            def add_entity(self, entity_id, attributes=None):
                # 具体实现
                pass

            def add_relation(self, source_id, target_id, relation_type, weight=1.0):
                # 具体实现
                pass

            def query(self, query):
                # 具体实现
                return results
    """

    def __init__(
        self,
        kg_type: str = "generic",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        if not kg_type or not isinstance(kg_type, str):
            raise ValueError(
                f"kg_type 必须为非空字符串, 当前: {kg_type}"
            )
        self.kg_type = kg_type
        # 图谱统计
        self._stats: Dict[str, int] = {"entities": 0, "relations": 0}

    def add_entity(self, entity_id: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        """添加实体 — 子类必须实现

        Args:
            entity_id: 实体唯一标识
            attributes: 实体属性字典
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 add_entity()"
        )

    def add_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        weight: float = 1.0,
    ) -> None:
        """添加关系 — 子类必须实现

        Args:
            source_id: 源实体 ID
            target_id: 目标实体 ID
            relation_type: 关系类型
            weight: 关系权重
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 add_relation()"
        )

    def query(self, query: Any) -> List[Tuple[str, str, str]]:
        """查询图谱 — 子类必须实现

        Args:
            query: 查询条件（可以是字符串/SPARQL/图模式等）

        Returns:
            查询结果列表（三元组：(源实体, 关系, 目标实体)）
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 query()"
        )

    def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        """获取实体信息

        Args:
            entity_id: 实体 ID

        Returns:
            实体属性字典，不存在时返回 None
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 get_entity()"
        )

    def get_kg_type(self) -> str:
        """返回知识图谱类型标识"""
        return self.kg_type

    def get_stats(self) -> Dict[str, int]:
        """返回图谱统计信息"""
        return dict(self._stats)


__all__ = ["BaseKnowledgeGraph"]