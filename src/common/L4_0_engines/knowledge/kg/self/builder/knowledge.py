# -*- coding: utf-8 -*-
"""知识图谱自构建 - 知识融合

包含: EntityExtractor、RelationExtractor、KnowledgeFusion
"""

from __future__ import annotations

import hashlib
import logging
from common.L1_0_definitions.brand import get_logger
import re
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from common.L4_0_engines.knowledge.graph.kg.self.builder.storage import KGStorage
from common.L1_0_definitions.types.kg.self.builder_types import KGRelation

logger = get_logger("kg_builder")


class EntityExtractor:
    """基于规则+词表的实体识别，不依赖重型NLP模型"""

    ENTITY_PATTERNS = [
        (re.compile(r'([\u4e00-\u9fa5]{2,6})(是|属于|为)([\u4e00-\u9fa5]{2,6})'), "is_a"),
        (re.compile(r'([\u4e00-\u9fa5]{2,8})(有|具有)([\u4e00-\u9fa5]{2,8})'), "has_attribute"),
        (re.compile(r'([\u4e00-\u9fa5]{2,6})(的)([\u4e00-\u9fa5]{2,8})(是|为)([\u4e00-\u9fa5]{2,8})'), "composite"),
        (re.compile(r'([\u4e00-\u9fa5]{2,8})(在|位于)([\u4e00-\u9fa5]{2,8})'), "located_in"),
        (re.compile(r'([\u4e00-\u9fa5]{2,6})(导致|引起|造成)([\u4e00-\u9fa5]{2,8})'), "causes"),
        (re.compile(r'([\u4e00-\u9fa5]{2,6})(用于|用来)([\u4e00-\u9fa5]{2,8})'), "used_for"),
        (re.compile(r'([\u4e00-\u9fa5]{2,6})(和|与)([\u4e00-\u9fa5]{2,6})(一样|类似|相同)'), "synonym"),
        (re.compile(r'([\u4e00-\u9fa5]{2,6})(由|从)([\u4e00-\u9fa5]{2,8})(组成|构成)'), "part_of"),
    ]

    ENTITY_PATTERNS_EN = [
        (re.compile(r'([A-Z][a-z]+)\s+is\s+(?:a|an)\s+([A-Za-z][a-z]+)'), "is_a"),
        (re.compile(r'([A-Z][a-z]+)\s+has\s+([a-z]+)'), "has_attribute"),
        (re.compile(r'([A-Z][a-z]+)\s+causes?\s+([a-z]+)'), "causes"),
        (re.compile(r'([A-Z][a-z]+)\s+is\s+used\s+for\s+([a-z]+)'), "used_for"),
        (re.compile(r'([A-Z][a-z]+)\s+is\s+located\s+in\s+([A-Za-z][a-z]+)'), "located_in"),
    ]

    COMMON_STOP_ENTITIES = {
        "这", "那", "什么", "怎么", "为什么", "哪里", "谁", "多少",
        "可以", "需要", "应该", "能够", "可能", "已经", "没有",
        "一个", "一些", "这个", "那个", "这些", "那些",
    }

    def __init__(self, vocab_manager: Optional[Any] = None,
                 kg_storage: Optional[KGStorage] = None,
                 embed_dim: int = 64):
        self._vocab = vocab_manager
        self._kg = kg_storage
        self._embed_dim = embed_dim
        self._entity_cache: OrderedDict = OrderedDict()
        self._cache_max = 500

    def extract_entities(self, text: str) -> List[Tuple[str, str, float]]:
        entities: List[Tuple[str, str, float]] = []

        for pattern, rel_type in self.ENTITY_PATTERNS:
            for m in pattern.finditer(text):
                groups = m.groups()
                if len(groups) >= 2:
                    subj = groups[0].strip()
                    obj = groups[-1].strip()
                    if subj not in self.COMMON_STOP_ENTITIES:
                        entities.append((subj, rel_type, 0.7))
                    if obj not in self.COMMON_STOP_ENTITIES and rel_type != "composite":
                        entities.append((obj, rel_type, 0.6))

        for pattern, rel_type in self.ENTITY_PATTERNS_EN:
            for m in pattern.finditer(text):
                groups = m.groups()
                if len(groups) >= 2:
                    subj = groups[0].strip()
                    obj = groups[-1].strip()
                    entities.append((subj.lower(), rel_type, 0.6))
                    entities.append((obj.lower(), rel_type, 0.5))

        nouns = self._extract_noun_phrases(text)
        for noun in nouns:
            if noun not in self.COMMON_STOP_ENTITIES and len(noun) >= 2:
                entities.append((noun, "candidate", 0.3))

        seen: Set[str] = set()
        deduped = []
        for name, rtype, conf in entities:
            if name.lower() not in seen:
                seen.add(name.lower())
                deduped.append((name, rtype, conf))

        return deduped[:50]

    def _extract_noun_phrases(self, text: str) -> List[str]:
        phrases = []
        noun_pattern = re.compile(
            r'[\u4e00-\u9fa5]{2,6}(?:系统|模型|网络|算法|数据|引擎|器|机|表|图|层|块|模块|单元|组件)')
        for m in noun_pattern.finditer(text):
            phrases.append(m.group())

        proper_pattern = re.compile(r'[A-Z][a-z]{2,}(?:\s[A-Z][a-z]{2,})?')
        for m in proper_pattern.finditer(text):
            word = m.group()
            if word not in {"Tiandao", "System", "This", "That", "There", "When", "Where"}:
                phrases.append(word.lower())

        return phrases

    def link_entity(self, name: str) -> Optional[str]:
        name_lower = name.strip().lower()
        if name_lower in self._entity_cache:
            return self._entity_cache[name_lower]

        if self._kg is not None:
            entity = self._kg.find_entity_by_name(name_lower)
            if entity:
                self._entity_cache[name_lower] = entity.id
                if len(self._entity_cache) > self._cache_max:
                    self._entity_cache.popitem(last=False)
                return entity.id

        normalized = name_lower.replace(" ", "_")
        if self._kg is not None:
            entity = self._kg.get_entity(normalized)
            if entity:
                self._entity_cache[name_lower] = normalized
                return normalized

        return None

    def generate_embedding(self, name: str) -> np.ndarray:
        h = hashlib.sha256(name.encode("utf-8")).digest()
        vec = np.frombuffer(h[:self._embed_dim], dtype=np.uint8).astype(np.float32) / 255.0
        if len(vec) < self._embed_dim:
            vec = np.pad(vec, (0, self._embed_dim - len(vec)))
        return vec[:self._embed_dim]


class RelationExtractor:
    """基于规则模式匹配的关系抽取"""

    ZH_PATTERNS = [
        (re.compile(r'([\u4e00-\u9fa5]+)是(一种|一个)?([\u4e00-\u9fa5]+)'), "is_a", (1, 3)),
        (re.compile(r'([\u4e00-\u9fa5]+)属于([\u4e00-\u9fa5]+)'), "is_a", (1, 2)),
        (re.compile(r'([\u4e00-\u9fa5]+)有([\u4e00-\u9fa5]+)'), "has_attribute", (1, 2)),
        (re.compile(r'([\u4e00-\u9fa5]+)位于([\u4e00-\u9fa5]+)'), "located_in", (1, 2)),
        (re.compile(r'([\u4e00-\u9fa5]+)导致([\u4e00-\u9fa5]+)'), "causes", (1, 2)),
        (re.compile(r'([\u4e00-\u9fa5]+)用于([\u4e00-\u9fa5]+)'), "used_for", (1, 2)),
        (re.compile(r'([\u4e00-\u9fa5]+)由([\u4e00-\u9fa5]+)组成'), "part_of", (2, 1)),
        (re.compile(r'([\u4e00-\u9fa5]+)包括([\u4e00-\u9fa5]+)'), "part_of", (2, 1)),
        (re.compile(r'([\u4e00-\u9fa5]+)生产([\u4e00-\u9fa5]+)'), "produces", (1, 2)),
        (re.compile(r'([\u4e00-\u9fa5]+)不是([\u4e00-\u9fa5]+)'), "opposite", (1, 2)),
    ]

    EN_PATTERNS = [
        (re.compile(r'([A-Za-z]+)\s+is\s+(?:a|an)\s+([A-Za-z]+)'), "is_a", (1, 2)),
        (re.compile(r'([A-Za-z]+)\s+has\s+([A-Za-z]+)'), "has_attribute", (1, 2)),
        (re.compile(r'([A-Za-z]+)\s+causes?\s+([A-Za-z]+)'), "causes", (1, 2)),
        (re.compile(r'([A-Za-z]+)\s+is\s+used\s+for\s+([A-Za-z]+)'), "used_for", (1, 2)),
        (re.compile(r'([A-Za-z]+)\s+consists?\s+of\s+([A-Za-z]+)'), "part_of", (2, 1)),
    ]

    STOP_WORDS = {"这", "那", "什么", "怎么", "一个", "一些", "这个", "那个"}

    def __init__(self):
        pass

    def extract(self, text: str, known_entities: Optional[Set[str]] = None
                ) -> List[Tuple[str, str, str, str, float]]:
        relations: List[Tuple[str, str, str, str, float]] = []

        for pattern, pred, groups_idx in self.ZH_PATTERNS:
            for m in pattern.finditer(text):
                g = m.groups()
                s_idx, o_idx = groups_idx[0] - 1, groups_idx[1] - 1
                subj = g[s_idx].strip()
                obj = g[o_idx].strip()
                if subj in self.STOP_WORDS or obj in self.STOP_WORDS:
                    continue
                if len(subj) < 2 or len(obj) < 2:
                    continue
                relations.append((subj, pred, obj, "pattern_zh", 0.75))

        for pattern, pred, groups_idx in self.EN_PATTERNS:
            for m in pattern.finditer(text):
                g = m.groups()
                s_idx, o_idx = groups_idx[0] - 1, groups_idx[1] - 1
                subj = g[s_idx].strip().lower()
                obj = g[o_idx].strip().lower()
                if len(subj) < 2 or len(obj) < 2:
                    continue
                relations.append((subj, pred, obj, "pattern_en", 0.65))

        return relations


class KnowledgeFusionKnowledge:
    """知识融合 — 置信度累积、冲突检测、时间衰减"""

    def __init__(self, kg_storage: KGStorage,
                 decay_rate: float = 0.001):
        self._kg = kg_storage
        self._decay_rate = decay_rate
        self._source_weights = {
            "user_correction": 1.0,
            "user_instruction": 0.95,
            "pattern_zh": 0.75,
            "pattern_en": 0.65,
            "data_fetcher": 0.60,
            "sensor": 0.50,
            "system": 0.50,
        }

    def add_relation(self, subject: str, predicate: str, obj: str,
                     confidence: float, source: str = "system",
                     metadata: Optional[Dict[str, Any]] = None) -> KGRelation:
        subj_id = self._normalize_id(subject)
        obj_id = self._normalize_id(obj)

        source_weight = self._source_weights.get(source, 0.50)
        weighted_conf = confidence * source_weight

        existing = self._kg.get_relation(subj_id, predicate, obj_id)
        if existing is not None:
            alpha = 0.7
            new_conf = existing.confidence * alpha + weighted_conf * (1 - alpha)
            new_conf = min(new_conf, 1.0)

            if source == "user_correction":
                new_conf = weighted_conf

            existing.confidence = round(new_conf, 4)
            existing.source = source
            existing.timestamp = time.time()
            if metadata:
                existing.metadata.update(metadata)
            self._kg.add_relation(existing)
            return existing

        new_rel = KGRelation(
            subject=subj_id, predicate=predicate, object=obj_id,
            confidence=round(weighted_conf, 4), source=source,
            metadata=metadata or {},
        )
        self._kg.add_relation(new_rel)
        return new_rel

    def detect_conflicts(self, entity_id: str) -> List[Tuple[KGRelation, KGRelation]]:
        relations = self._kg.get_relations_of(entity_id)
        conflicts = []
        for i in range(len(relations)):
            for j in range(i + 1, len(relations)):
                r1, r2 = relations[i], relations[j]
                if r1.predicate == r2.predicate and r1.object != r2.object:
                    conflicts.append((r1, r2))
                if (r1.predicate == "is_a" and r2.predicate == "opposite"
                        and r1.object == r2.object):
                    conflicts.append((r1, r2))
        return conflicts

    def apply_decay(self, entity_id: str) -> int:
        relations = self._kg.get_relations_of(entity_id)
        now = time.time()
        updated = 0
        for rel in relations:
            days = (now - rel.timestamp) / 86400.0
            decay = 1.0 - self._decay_rate * days
            new_conf = rel.confidence * max(decay, 0.1)
            if abs(new_conf - rel.confidence) > 0.001:
                rel.confidence = round(new_conf, 4)
                self._kg.add_relation(rel)
                updated += 1
        return updated

    def _normalize_id(self, name: str) -> str:
        return name.strip().lower().replace(" ", "_")


# 历史别名（L37 兼容：旧名 KnowledgeFusion → KnowledgeFusionKnowledge）
KnowledgeFusion = KnowledgeFusionKnowledge
