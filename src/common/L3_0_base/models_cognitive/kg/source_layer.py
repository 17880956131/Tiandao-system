# -*- coding: utf-8 -*-
import time
import uuid
from typing import Dict, Tuple, Optional, Any, List
from dataclasses import dataclass, field
from enum import Enum
import logging

from common.L3_0_base import BaseModule


class SourceType(Enum):
    BOOK = "book"
    PAPER = "paper"
    ENCYCLOPEDIA = "encyclopedia"
    WEBSITE = "website"
    API = "api"
    EXPERT_WITNESS = "expert_witness"
    USER_FEEDBACK = "user_feedback"
    COMPUTED = "computed"
    UNKNOWN = "unknown"


class SourceTrust(Enum):
    VERIFIED = "verified"
    TRUSTED = "trusted"
    STANDARD = "standard"
    UNVERIFIED = "unverified"
    DISPUTED = "disputed"


@dataclass
class FactRecord:
    subject: str
    predicate: str
    object: str
    confidence: float = 0.5
    source_layer_id: str = ""
    know_time: float = 0.0
    pub_time: float = 0.0
    learn_time: float = 0.0
    record_id: str = ""
    evidence: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    is_retracted: bool = False
    retraction_reason: str = ""

    def __post_init__(self):
        if not self.record_id:
            self.record_id = f"fact_{uuid.uuid4().hex[:12]}"


@dataclass
class SourceLayer:
    layer_id: str
    name: str
    description: str
    source_type: SourceType = SourceType.UNKNOWN
    trust: SourceTrust = SourceTrust.STANDARD
    publication_year: int = 0
    publisher: str = ""
    isbn: str = ""
    url: str = ""
    priority: int = 5
    verification_count: int = 0
    dispute_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0

    def __post_init__(self):
        if self.created_at == 0.0:
            self.created_at = time.time()
        if not self.layer_id:
            self.layer_id = f"src_{uuid.uuid4().hex[:12]}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "name": self.name,
            "description": self.description,
            "source_type": self.source_type.value,
            "trust": self.trust.value,
            "publication_year": self.publication_year,
            "publisher": self.publisher,
            "isbn": self.isbn,
            "url": self.url,
            "priority": self.priority,
            "verification_count": self.verification_count,
            "dispute_count": self.dispute_count,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }


class KGSourceLayerRegistry(BaseModule):
    """
    知识图谱来源层级注册表

    每个来源层级代表一个独立的知识来源命名空间：
    - "大英百科全书1990年版"   → SourceType.ENCYCLOPEDIA, SourceTrust.TRUSTED
    - "某网友论坛2023年贴子"    → SourceType.WEBSITE, SourceTrust.UNVERIFIED
    - "Nature期刊2020年论文"    → SourceType.PAPER, SourceTrust.VERIFIED

    核心规则：
    1. 每个来源层有独立的 (subject, predicate) → object 映射
    2. 不同来源层之间的相同三元组**不互相覆盖**
    3. 查询时可指定来源层（"根据大英百科全书1990年"）
    4. 默认合并时按优先级排序
    """

    def __init__(self):
        super().__init__(name='KGSourceLayerRegistry')
        self._layers: Dict[str, SourceLayer] = {}
        self._layer_facts: Dict[str, Dict[Tuple[str, str], List[FactRecord]]] = {}

    def register_layer(
        self,
        name: str,
        description: str = "",
        source_type: SourceType = SourceType.UNKNOWN,
        trust: SourceTrust = SourceTrust.STANDARD,
        publication_year: int = 0,
        publisher: str = "",
        isbn: str = "",
        url: str = "",
        priority: Optional[int] = None,
    ) -> SourceLayer:
        if priority is None:
            priority = self._default_priority(trust)

        layer = SourceLayer(
            layer_id="",
            name=name,
            description=description,
            source_type=source_type,
            trust=trust,
            publication_year=publication_year,
            publisher=publisher,
            isbn=isbn,
            url=url,
            priority=priority,
        )
        self._layers[layer.layer_id] = layer
        self._layer_facts[layer.layer_id] = {}

        self.logger.info(
            "注册来源层: %s (type=%s trust=%s priority=%d)",
            name, source_type.value, trust.value, priority
        )
        return layer

    def _default_priority(self, trust: SourceTrust) -> int:
        return {
            SourceTrust.VERIFIED: 10,
            SourceTrust.TRUSTED: 8,
            SourceTrust.STANDARD: 5,
            SourceTrust.UNVERIFIED: 3,
            SourceTrust.DISPUTED: 1,
        }.get(trust, 5)

    def add_fact(
        self,
        layer_id: str,
        subject: str,
        predicate: str,
        object: str,
        confidence: float = 0.5,
        know_time: float = 0.0,
        pub_time: float = 0.0,
        evidence: str = "",
    ) -> Optional[FactRecord]:
        if layer_id not in self._layers:
            self.logger.warning("来源层 %s 未注册", layer_id)
            return None

        if know_time == 0.0:
            know_time = time.time()
        if pub_time == 0.0:
            pub_time = know_time

        record = FactRecord(
            subject=subject,
            predicate=predicate,
            object=object,
            confidence=confidence,
            source_layer_id=layer_id,
            know_time=know_time,
            pub_time=pub_time,
            learn_time=time.time(),
            evidence=evidence,
        )

        key = (subject, predicate)
        if key not in self._layer_facts[layer_id]:
            self._layer_facts[layer_id][key] = []
        self._layer_facts[layer_id][key].append(record)

        return record

    def add_facts_batch(
        self,
        layer_id: str,
        triples: List[Tuple[str, str, str, float, float, float, str]],
    ) -> List[FactRecord]:
        results = []
        for subj, pred, obj, conf, kt, pt, ev in triples:
            rec = self.add_fact(layer_id, subj, pred, obj, conf, kt, pt, ev)
            if rec:
                results.append(rec)
        return results

    def get_layer(self, layer_id: str) -> Optional[SourceLayer]:
        return self._layers.get(layer_id)

    def get_layer_by_name(self, name: str) -> Optional[SourceLayer]:
        for lid, layer in self._layers.items():
            if layer.name == name:
                return layer
        return None

    def list_layers(self) -> List[SourceLayer]:
        return sorted(
            self._layers.values(),
            key=lambda l: (l.priority, l.publication_year),
            reverse=True,
        )

    def query_layer(
        self,
        layer_id: str,
        subject: str,
        predicate: str,
    ) -> List[FactRecord]:
        if layer_id not in self._layer_facts:
            return []
        key = (subject, predicate)
        records = self._layer_facts[layer_id].get(key, [])
        return sorted(records, key=lambda r: r.confidence, reverse=True)

    def query_all_layers(
        self,
        subject: str,
        predicate: str,
    ) -> Dict[str, List[FactRecord]]:
        results = {}
        for lid in self._layers:
            records = self.query_layer(lid, subject, predicate)
            if records:
                results[lid] = records
        return results

    def query_by_source(
        self,
        subject: str,
        predicate: str,
        source_name: str,
    ) -> List[FactRecord]:
        layer = self.get_layer_by_name(source_name)
        if layer is None:
            return []
        return self.query_layer(layer.layer_id, subject, predicate)

    def query_merged(
        self,
        subject: str,
        predicate: str,
        max_results: int = 5,
    ) -> List[Dict[str, Any]]:
        all_layers = self.query_all_layers(subject, predicate)
        if not all_layers:
            return []

        merged: Dict[str, Dict[str, Any]] = {}

        for lid, records in all_layers.items():
            layer = self._layers.get(lid)
            priority = layer.priority if layer else 5
            trust = layer.trust.value if layer else "standard"
            source_name = layer.name if layer else lid

            for rec in records:
                obj = rec.object
                if obj not in merged:
                    merged[obj] = {
                        "object": obj,
                        "best_confidence": rec.confidence,
                        "source_count": 1,
                        "sources": [{
                            "layer_id": lid,
                            "source_name": source_name,
                            "trust": trust,
                            "priority": priority,
                            "confidence": rec.confidence,
                            "evidence": rec.evidence[:200],
                            "pub_time": rec.pub_time,
                        }],
                        "conflict": False,
                    }
                else:
                    merged[obj]["source_count"] += 1
                    merged[obj]["sources"].append({
                        "layer_id": lid,
                        "source_name": source_name,
                        "trust": trust,
                        "priority": priority,
                        "confidence": rec.confidence,
                        "evidence": rec.evidence[:200],
                        "pub_time": rec.pub_time,
                    })
                    if rec.confidence > merged[obj]["best_confidence"]:
                        merged[obj]["best_confidence"] = rec.confidence

        result_list = list(merged.values())

        if len(result_list) > 1:
            objects = set(r["object"] for r in result_list)
            if len(objects) == len(result_list):
                for r in result_list:
                    r["conflict"] = True

        result_list.sort(
            key=lambda r: (
                r["best_confidence"] * r["source_count"] /
                (1 + sum(1 for s in r["sources"] if s["trust"] == "verified"))
            ),
            reverse=True,
        )

        return result_list[:max_results]

    def retract_fact(self, record_id: str, reason: str = "manual_retraction") -> bool:
        for lid, facts_dict in self._layer_facts.items():
            for key, records in facts_dict.items():
                for rec in records:
                    if rec.record_id == record_id:
                        rec.is_retracted = True
                        rec.retraction_reason = reason
                        return True
        return False

    def get_statistics(self) -> Dict[str, Any]:
        total_facts = sum(
            len(records) for facts in self._layer_facts.values()
            for records in facts.values()
        )
        layer_stats = {}
        for lid, layer in self._layers.items():
            facts_dict = self._layer_facts.get(lid, {})
            layer_stats[layer.name] = {
                "layer_id": lid,
                "trust": layer.trust.value,
                "priority": layer.priority,
                "facts": sum(len(v) for v in facts_dict.values()),
            }

        return {
            "total_layers": len(self._layers),
            "total_facts": total_facts,
            "layers": layer_stats,
        }


__all__ = [
    "SourceType",
    "SourceTrust",
    "FactRecord",
    "SourceLayer",
    "KGSourceLayerRegistry",
]
