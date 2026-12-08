# -*- coding: utf-8 -*-
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field
import logging

from common.L3_0_base import BaseModule
from ..web_learning.event import WebLearningStorage, WebLearningStatus


from common.L4_0_engines.cognitive.language.consciousness.language.consciousness.provenance import ConceptProvenance


class KnowledgeTracer(BaseModule):
    """
    知识溯源器

    每一个概念都可以回溯到来源：
    - 哪次联网查询
    - 哪个网页/API
    - 注入时的时间戳
    - 置信度演变轨迹
    - 是否被后续修正

    这为"你怎么知道这个的？"提供了完整答案。
    """

    def __init__(self, web_storage: WebLearningStorage, kg: Optional[Any] = None):
        super().__init__(name='KnowledgeTracer')
        self.web_storage = web_storage
        self.kg = kg

        self._provenance_index: Dict[str, ConceptProvenance] = {}
        self._built = False

    def build_index(self):
        self._provenance_index.clear()

        events = self.web_storage.search(limit=10000)
        for event in events:
            for concept in event.new_concepts + event.affected_concepts:
                if concept not in self._provenance_index:
                    self._provenance_index[concept] = ConceptProvenance(
                        concept_name=concept,
                        first_seen_at=event.query_timestamp,
                    )
                prov = self._provenance_index[concept]
                if event.event_id not in prov.source_event_ids:
                    prov.source_event_ids.append(event.event_id)

                if event.query_timestamp < prov.first_seen_at:
                    prov.first_seen_at = event.query_timestamp

                prov.confidence_trajectory.append({
                    "timestamp": event.query_timestamp,
                    "confidence": event.confidence_current,
                    "status": event.status.value,
                    "event_id": event.event_id,
                })

                if event.status == WebLearningStatus.CORRECTED:
                    prov.correction_count += 1
                    prov.last_correction_at = event.query_timestamp

                prov.current_confidence = max(
                    prov.current_confidence, event.confidence_current
                )

        for concept, prov in self._provenance_index.items():
            if self.kg is not None and hasattr(self.kg, 'get_node'):
                prov.kg_node_exists = bool(self.kg.get_node(concept))
            prov.maturity_score = min(1.0, len(prov.source_event_ids) * 0.1)
            if prov.correction_count == 0 and prov.current_confidence > 0.7:
                prov.status = "consolidated"
            elif prov.current_confidence > 0.5:
                prov.status = "stable"
            elif prov.current_confidence > 0.2:
                prov.status = "uncertain"
            else:
                prov.status = "unreliable"

        self._built = True

    def trace(self, concept_name: str, detail_level: str = "full") -> Dict[str, Any]:
        if not self._built:
            self.build_index()

        prov = self._provenance_index.get(concept_name)
        if prov is None:
            return {
                "concept": concept_name,
                "found": False,
                "message": f"概念 '{concept_name}' 未被系统通过联网学习获取",
            }

        base = {
            "concept": prov.concept_name,
            "found": True,
            "first_seen": prov.first_seen_at,
            "source_count": len(prov.source_event_ids),
            "current_confidence": prov.current_confidence,
            "corrections": prov.correction_count,
            "kg_node_exists": prov.kg_node_exists,
            "maturity": prov.maturity_score,
            "status": prov.status,
        }

        if detail_level == "summary":
            return base

        if detail_level in ("medium", "full"):
            base["confidence_trajectory"] = prov.confidence_trajectory[-10:]

        if detail_level == "full" and prov.source_event_ids:
            details = []
            for eid in prov.source_event_ids[-5:]:
                event = self.web_storage.load(eid)
                if event:
                    details.append({
                        "event_id": eid,
                        "timestamp": event.query_timestamp,
                        "query": event.query_text[:100],
                        "source_urls": event.search_urls[:3],
                        "confidence_at_time": event.confidence_initial,
                        "triples_related": [
                            t for t in event.extracted_triples
                            if t.get("subj") == concept_name or t.get("obj") == concept_name
                        ][:5],
                    })
            base["source_event_details"] = details

        return base

    def trace_all(self, min_confidence: float = 0.0) -> List[Dict[str, Any]]:
        if not self._built:
            self.build_index()

        results = []
        for concept, prov in self._provenance_index.items():
            if prov.current_confidence >= min_confidence:
                results.append(self.trace(concept, detail_level="summary"))
        results.sort(key=lambda r: r["current_confidence"], reverse=True)
        return results

    def find_concepts_by_source(self, url_pattern: str) -> List[str]:
        concepts = []
        events = self.web_storage.search(limit=5000)
        for event in events:
            for url in event.search_urls:
                if url_pattern in url:
                    concepts.extend(event.new_concepts)
        return list(set(concepts))

    def get_concept_timeline(self, concept_name: str) -> List[Dict[str, Any]]:
        if not self._built:
            self.build_index()

        prov = self._provenance_index.get(concept_name)
        if prov is None:
            return []

        timeline = sorted(prov.confidence_trajectory, key=lambda x: x["timestamp"])
        return timeline

    def get_statistics(self) -> Dict[str, Any]:
        if not self._built:
            self.build_index()

        concepts = list(self._provenance_index.values())
        by_status = {}
        for c in concepts:
            by_status[c.status] = by_status.get(c.status, 0) + 1

        return {
            "total_concepts_tracked": len(concepts),
            "by_status": by_status,
            "avg_confidence": (
                sum(c.current_confidence for c in concepts) / max(len(concepts), 1)
            ),
            "total_corrections": sum(c.correction_count for c in concepts),
            "concepts_with_kg_node": sum(1 for c in concepts if c.kg_node_exists),
        }


__all__ = [
    "ConceptProvenance",
    "KnowledgeTracer",
]
