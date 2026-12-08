# -*- coding: utf-8 -*-
"""知识图谱自构建 - 构建器核心

KGSelfBuilder: 知识图谱自构建引擎统一入口
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import os
import threading
import time
from typing import Any, Dict, List, Optional, Set

import numpy as np

from common.L1_0_definitions.types.kg.self.builder_types import KGEntity, KGRelation

logger = get_logger("kg_builder")


class KGSelfBuilder:
    """知识图谱自构建引擎 — 统一入口"""

    def __init__(self, db_path: str = None,
                 json_path: str = None,
                 embed_dim: int = 64,
                 vocab_manager: Optional[Any] = None):
        from common.L4_0_engines.knowledge.kg.self.builder.knowledge import (
            EntityExtractor, KnowledgeFusion, RelationExtractor,
        )
        from common.L4_0_engines.knowledge.graph.kg.self.builder.storage import KGStorage
        self.storage = KGStorage(db_path=db_path, json_path=json_path)
        self.entity_extractor = EntityExtractor(
            vocab_manager=vocab_manager, kg_storage=self.storage,
            embed_dim=embed_dim)
        self.relation_extractor = RelationExtractor()
        self.fusion = KnowledgeFusion(kg_storage=self.storage)
        self._lock = threading.RLock()
        self._processed_count: int = 0
        self._embed_dim = embed_dim

    def process_text(self, text: str, source: str = "system"
                     ) -> Dict[str, Any]:
        with self._lock:
            self._processed_count += 1
            entities = self.entity_extractor.extract_entities(text)

            new_entities = []
            for name, etype, conf in entities:
                existing = self.entity_extractor.link_entity(name)
                if existing is not None:
                    ent = self.storage.get_entity(existing)
                    if ent:
                        ent.confidence = min(ent.confidence + conf * 0.1, 1.0)
                        ent.entity_type = etype if not ent.entity_type else ent.entity_type
                        ent.updated_at = time.time()
                        self.storage.add_entity(ent)
                        continue

                eid = name.strip().lower().replace(" ", "_")
                emb = self.entity_extractor.generate_embedding(name)
                entity = KGEntity(
                    id=eid, name=name, entity_type=etype,
                    embedding=emb, confidence=conf,
                    source=source,
                )
                self.storage.add_entity(entity)
                new_entities.append(eid)

            relations = self.relation_extractor.extract(text)
            new_relations = []
            for subj, pred, obj, rsource, rconf in relations:
                s_id = self._resolve_id(subj)
                o_id = self._resolve_id(obj)
                rel = self.fusion.add_relation(
                    s_id, pred, o_id, rconf, source=rsource)
                new_relations.append(rel.key)

            return {
                "entities_found": len(entities),
                "new_entities": len(new_entities),
                "new_relations": len(new_relations),
                "source": source,
            }

    def process_batch(self, texts: List[str], source: str = "system"
                      ) -> List[Dict[str, Any]]:
        return [self.process_text(t, source) for t in texts]

    def check_consistency(self) -> List[Dict[str, Any]]:
        issues = []
        entities = self.storage.get_all_entities(limit=500)
        for entity in entities:
            conflicts = self.fusion.detect_conflicts(entity.id)
            if conflicts:
                for r1, r2 in conflicts:
                    issues.append({
                        "type": "conflict",
                        "entity": entity.id,
                        "relation_a": r1.to_dict(),
                        "relation_b": r2.to_dict(),
                    })
        return issues

    def suggest_merges(self, similarity_threshold: float = 0.85
                       ) -> List[Tuple[str, str, float]]:
        entities = self.storage.get_all_entities(limit=200)
        suggestions = []
        embeddings = []
        ids = []
        for e in entities:
            if e.embedding is not None:
                embeddings.append(e.embedding)
                ids.append(e.id)
        if len(embeddings) < 2:
            return []

        emb_matrix = np.array([e for e in embeddings], dtype=np.float32)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                v1 = emb_matrix[i]
                v2 = emb_matrix[j]
                norm = np.linalg.norm(v1) * np.linalg.norm(v2)
                if norm == 0:
                    continue
                sim = float(np.dot(v1, v2) / norm)
                if sim > similarity_threshold:
                    suggestions.append((ids[i], ids[j], round(sim, 4)))
        suggestions.sort(key=lambda x: -x[2])
        return suggestions[:20]

    def merge_entities(self, source_id: str, target_id: str) -> bool:
        source_ent = self.storage.get_entity(source_id)
        target_ent = self.storage.get_entity(target_id)
        if not source_ent or not target_ent:
            return False

        source_rels = self.storage.get_relations_of(source_id)
        for rel in source_rels:
            if rel.subject == source_id:
                rel.subject = target_id
            if rel.object == source_id:
                rel.object = target_id
            self.storage.add_relation(rel)

        self.fusion.add_relation(
            source_id, "synonym", target_id, 1.0, source="system")

        logger.info("合并概念: %s → %s", source_id, target_id)
        return True

    def get_subgraph(self, entity_id: str, depth: int = 1) -> Dict[str, Any]:
        visited: Set[str] = set()
        entities: List[Dict[str, Any]] = []
        relations: List[Dict[str, Any]] = []

        def _walk(eid: str, d: int):
            if d < 0 or eid in visited:
                return
            visited.add(eid)
            ent = self.storage.get_entity(eid)
            if ent:
                entities.append(ent.to_dict())
            for rel in self.storage.get_relations_of(eid):
                relations.append(rel.to_dict())
                neighbor = rel.object if rel.subject == eid else rel.subject
                _walk(neighbor, d - 1)

        _walk(entity_id, depth)
        return {"entities": entities, "relations": relations, "root": entity_id}

    def _resolve_id(self, name: str) -> str:
        linked = self.entity_extractor.link_entity(name)
        if linked:
            return linked
        return name.strip().lower().replace(" ", "_")

    def get_stats(self) -> Dict[str, Any]:
        return {
            "storage": self.storage.get_stats(),
            "processed_count": self._processed_count,
        }

    def close(self) -> None:
        self.storage.close()


def demo_kg_builder():
    print("=" * 60)
    print("  🧠 天道系统 - 知识图谱自构建演示")
    print("=" * 60)

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "kg_demo.db")
        json_path = os.path.join(tmpdir, "kg_demo.json")

        builder = KGSelfBuilder(db_path=db_path, json_path=json_path, embed_dim=64)

        texts = [
            "苹果是一种水果，有红色和酸甜的味道。",
            "香蕉是水果，有黄色的外表。",
            "苹果位于果园，由果农种植。",
            "水果包括苹果和香蕉。",
            "An apple is a fruit and has red color.",
            "编程用于解决实际问题，由算法组成。",
        ]

        for text in texts:
            result = builder.process_text(text, source="demo")
            print(f"  📝 \"{text[:40]}...\" → 实体{result['entities_found']} 新实体{result['new_entities']} 新关系{result['new_relations']}")

        print(f"\n📊 统计: {builder.get_stats()}")

        print("\n🔍 一致性检查:")
        issues = builder.check_consistency()
        print(f"  {'发现' if issues else '无'} 冲突 ({len(issues)}条)")

        print("\n🔗 合并建议:")
        merges = builder.suggest_merges(similarity_threshold=0.5)
        for s, t, sim in merges[:5]:
            print(f"  {s} ≈ {t} (相似度: {sim})")

        subgraph = builder.get_subgraph("apple", depth=1)
        entities = subgraph["entities"]
        relations = subgraph["relations"]
        print(f"\n🌐 子图 (apple, depth=1): {len(entities)}实体, {len(relations)}关系")
        for r in relations:
            print(f"  {r['subject']} --[{r['predicate']}]--> {r['object']} (置信度:{r['confidence']})")

        builder.close()

    print("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_kg_builder()
