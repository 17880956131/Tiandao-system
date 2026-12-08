# -*- coding: utf-8 -*-
"""知识引擎系统 (KnowledgeEngine)

与天道 (Tiandao) 同级的 C4 独立业务系统（L6 业务层）。
负责知识图谱构建、存储、检索、推理、演化。

[架构-品牌分离] 本目录是规范入口（arch_name: KnowledgeEngine）。
品牌层 systems.tianshu 仅作向后兼容再导出薄壳。
"""

import os
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseBusinessSystem

from systems.knowledge_engine.collector import KnowledgeCollector
from systems.knowledge_engine.config import TianshuConfig
from systems.knowledge_engine.embedding import ConceptEmbedding
from systems.knowledge_engine.extractor import EntityRelationExtractor
from systems.knowledge_engine.fusion import KnowledgeFusion
from systems.knowledge_engine.reasoning import ReasoningEngine
from systems.knowledge_engine.storage import GraphStorage
from systems.knowledge_engine.sync import CognitiveMatrixSync

logger = logging.getLogger("knowledge_engine")


class KnowledgeEngineSystem(BaseBusinessSystem):
    """知识引擎系统 — 知识图谱认知子系统 (统一编排器)

    使用:
        engine = KnowledgeEngineSystem()
        engine.ingest_text("苹果是一种水果，有红色。")
        results = engine.query("红色的水果有哪些？")
    """

    def __init__(self, config: Optional[TianshuConfig] = None):
        self._config = config or TianshuConfig()
        self._config.ensure_dirs()
        super().__init__(
            name="knowledge_engine_system",
            config={"data_dir": self._config.data_dir},
        )
        self._ingest_count: int = 0

    def _init_components(self) -> None:
        """初始化所有子组件"""
        self.collector = KnowledgeCollector(max_queue=200)
        self.extractor = EntityRelationExtractor()
        self.fusion = KnowledgeFusion(
            source_weights=self._config.source_weights,
            alpha=self._config.fusion_default_alpha)
        self.storage = GraphStorage(
            db_path=self._config.graph_db_path,
            json_path=os.path.join(
                self._config.data_dir, "graph_snapshot.json"))
        self.reasoning = ReasoningEngine(
            depth_limit=self._config.reasoning_depth_limit)
        self.embedding = ConceptEmbedding(
            embed_dim=self._config.embed_dim,
            storage_path=self._config.embeddings_path)
        self.sync_manager = CognitiveMatrixSync(
            sync_interval=self._config.sync_interval_ticks)

        self.register_component("collector", self.collector)
        self.register_component("extractor", self.extractor)
        self.register_component("fusion", self.fusion)
        self.register_component("storage", self.storage)
        self.register_component("reasoning", self.reasoning)
        self.register_component("embedding", self.embedding)
        self.register_component("sync_manager", self.sync_manager)

    def _bind_components(self) -> None:
        """绑定组件间依赖"""
        self.sync_manager.bind_storage(self.storage)
        self.sync_manager.bind_embedding(self.embedding)

    def _on_bootstrap(self, seed_knowledge: Optional[List[Tuple[str, str, str, str]]] = None, **kwargs) -> int:
        """初始化种子知识 (subject, predicate, object, entity_type)"""
        count = 0
        seeds = seed_knowledge or [
            ("水果", "is_a", "食物", "category"),
            ("苹果", "is_a", "水果", "fruit"),
            ("香蕉", "is_a", "水果", "fruit"),
            ("苹果", "has_attribute", "红色", ""),
            ("香蕉", "has_attribute", "黄色", ""),
            ("水果", "has_attribute", "可食用", ""),
            ("厨房", "is_a", "房间", "location"),
            ("冰箱", "located_in", "厨房", "appliance"),
        ]
        for subj, pred, obj, etype in seeds:
            self.storage.add_entity(subj, subj, entity_type=etype or "", source="bootstrap")
            self.embedding.init_from_hash(subj)
        for subj, pred, obj, etype in seeds:
            if pred:
                self.storage.add_relation(subj, pred, obj, 1.0, "bootstrap")
                count += 1
        logger.info("知识引擎 bootstrap: %d 条种子知识", count)
        return count

    def _on_shutdown(self) -> None:
        """关闭系统"""
        self.embedding.save()
        self.storage.close()
        logger.info("知识引擎系统已关闭")

    def _build_stats(self) -> Dict[str, Any]:
        """额外统计字段"""
        return {"ingest_count": self._ingest_count}

    def ingest_text(self, text: str, source: str = "user",
                     metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """从文本中提取知识"""
        with self._lock:
            self._ingest_count += 1

            record = self.collector.collect(source, "text", text,
                                              metadata=metadata)

            entities = self.extractor.extract_entities(text)
            relations = self.extractor.extract_relations(text)

            new_entities = 0
            for name, etype, conf in entities:
                eid = name.strip().lower().replace(" ", "_")
                existing = self.storage.find_entity_by_name(name)
                if existing is None:
                    self.storage.add_entity(
                        eid, name, entity_type=etype or "", confidence=conf,
                        source=source)
                    self.embedding.init_from_hash(eid)
                    new_entities += 1

            new_relations = 0
            for subj, pred, obj, rsource, rconf in relations:
                s_id = subj.strip().lower().replace(" ", "_")
                o_id = obj.strip().lower().replace(" ", "_")
                self.storage.add_entity(s_id, subj, source=source)
                self.storage.add_entity(o_id, obj, source=source)
                self.embedding.init_from_hash(s_id)
                self.embedding.init_from_hash(o_id)
                self.storage.add_relation(s_id, pred, o_id, rconf, rsource)
                new_relations += 1

            return {
                "entities_found": len(entities),
                "new_entities": new_entities,
                "new_relations": new_relations,
                "source": source,
            }

    def ingest_structured(self, structured_data: Dict[str, Any],
                           source: str = "tianwang") -> Dict[str, Any]:
        """从天网结构化感知数据中提取知识"""
        self.collector.collect(source, "structured", structured_data)
        relations = self.extractor.extract_from_structured(structured_data)

        new_relations = 0
        for subj, pred, obj, rsource, rconf in relations:
            s_id = subj.strip().lower().replace(" ", "_")
            o_id = obj.strip().lower().replace(" ", "_")
            self.storage.add_entity(s_id, subj, source=source)
            self.storage.add_entity(o_id, obj, source=source)
            self.embedding.init_from_hash(s_id)
            self.embedding.init_from_hash(o_id)
            self.storage.add_relation(s_id, pred, o_id, rconf, rsource)
            new_relations += 1

        return {"structured_relations": len(relations),
                "new_relations": new_relations}

    def query(self, query_str: str) -> Dict[str, Any]:
        """查询知识图谱 (支持自然语言字符串)"""
        def entity_getter(name: str) -> Optional[Dict[str, Any]]:
            return self.storage.find_entity_by_name(name)

        def relation_getter(name: str, rel: str = "") -> List[str]:
            e = self.storage.find_entity_by_name(name)
            if e is None:
                return []
            relations = self.storage.get_relations_of(e["id"], predicate=rel)
            results = []
            for r in relations:
                if r["subject"] == e["id"]:
                    results.append(r["object"])
                else:
                    results.append(r["subject"])
            return results

        return self.reasoning.answer_query(
            query_str, entity_getter, relation_getter)

    def get_subgraph(self, entity_name: str, depth: int = 1) -> Dict[str, Any]:
        """获取实体子图"""
        ent = self.storage.find_entity_by_name(entity_name)
        if not ent:
            return {"entities": [], "relations": [], "root": entity_name}

        visited: set = set()
        entities: List[Dict[str, Any]] = []
        relations: List[Dict[str, Any]] = []

        def walk(eid: str, d: int):
            if d < 0 or eid in visited:
                return
            visited.add(eid)
            e = self.storage.get_entity(eid)
            if e:
                entities.append(e)
            for r in self.storage.get_relations_of(eid):
                relations.append(r)
                neighbor = r["object"] if r["subject"] == eid else r["subject"]
                walk(neighbor, d - 1)

        walk(ent["id"], depth)
        return {"entities": entities, "relations": relations,
                "root": entity_name, "depth": depth}

    def query_dynamic(self, entity_name: str,
                       cognitive_energy: float = 0.5,
                       cognitive_entropy: float = 0.3,
                       cognitive_attention: float = 0.5) -> Dict[str, Any]:
        """动态知识检索 — 认知状态驱动的检索深度

        借鉴斯坦福论文: 根据当前认知状态动态决定检索深度和策略

        规则:
          - 高能量(>0.7): 深度探索 (depth=3), 主动连接远处概念
          - 高熵(>0.5): 扩散检索 (depth=2), 发散联想
          - 高注意力(>0.6): 聚焦检索 (depth=1), 精确匹配
          - 正常: depth=2, 平衡探索
        """
        energy = float(np.clip(cognitive_energy, 0.0, 1.0))
        entropy = float(np.clip(cognitive_entropy, 0.0, 1.0))
        attn = float(np.clip(cognitive_attention, 0.0, 1.0))

        if energy > 0.7:
            depth = 3
        elif entropy > 0.5:
            depth = 2
        elif attn > 0.6:
            depth = 1
        else:
            depth = 2

        sg = self.get_subgraph(entity_name, depth=depth)

        high_confidence = []
        for r in sg.get("relations", []):
            if r.get("confidence", 0) > 0.5:
                high_confidence.append(r)
            if len(high_confidence) >= 10:
                break

        return {
            "entity": entity_name,
            "depth": depth,
            "energy": energy,
            "strategy": ("deep_explore" if depth >= 3 else
                          "divergent" if entropy > 0.5 else
                          "focused" if attn > 0.6 else "balanced"),
            "subgraph": sg,
            "high_confidence_relations": high_confidence,
            "entity_count": len(sg.get("entities", [])),
            "relation_count": len(sg.get("relations", [])),
        }

    def sync_with_matrix(self, active_entities: Optional[List[str]] = None
                          ) -> Dict[str, Any]:
        """触发一次与认知矩阵的同步"""
        return self.sync_manager.tick(active_entities=active_entities)

    def bind_matrix(self, matrix: Any) -> None:
        self.sync_manager.bind_matrix(matrix)

    def snapshot(self) -> str:
        """导出知识快照到天牢"""
        return self.storage.export_snapshot()


# 向后兼容别名（品牌名 → 中性名）
KnowledgeSystem = KnowledgeEngineSystem


__all__ = [
    "TianshuConfig", "KnowledgeCollector", "EntityRelationExtractor",
    "KnowledgeFusion", "GraphStorage", "ReasoningEngine",
    "ConceptEmbedding", "CognitiveMatrixSync", "KnowledgeEngineSystem",
    "KnowledgeSystem",
]

TianshuSystem = KnowledgeSystem  # [品牌兼容] 旧名别名指向同一类（新代码请用 KnowledgeSystem）
