# -*- coding: utf-8 -*-
"""天书系统 — 实体关系抽取

从文本中抽取 (subject, predicate, object), 基于规则模式 + 词汇表匹配
"""

import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("tianshu.extractor")


from common.L3_0_base import BaseModule
class EntityRelationExtractor(BaseModule):
    """实体关系抽取器 — 规则模式 + 名词短语 + 实体链接"""

    _tiandao_meta = {
        "name": "entity_relation_extractor",
        "brain_region": "perirhinal_cortex",
        "brain_function": "鼻周皮层 — 实体关系抽取",
        "role": "auxiliary",
        "modality": "text",
        "trainable": False,
        "call_method": "extract_entities",
        "description": "从文本中抽取实体和关系（规则模式+名词短语）",
    }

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
        self._extract_count: int = 0
        self._entity_count: int = 0

    def extract_entities(self, text: str) -> List[Tuple[str, str, float]]:
        entities: List[Tuple[str, str, float]] = []
        noun_pat = re.compile(r'[\u4e00-\u9fa5]{2,6}')
        seen: Set[str] = set()
        for m in noun_pat.finditer(text):
            word = m.group()
            if word not in self.STOP_WORDS and word not in seen:
                seen.add(word)
                entities.append((word, "candidate", 0.3))

        for m in re.finditer(r'[A-Z][a-z]{2,}', text):
            word = m.group().lower()
            if word not in seen:
                seen.add(word)
                entities.append((word, "candidate", 0.3))

        self._entity_count += len(entities)
        return entities[:50]

    def extract_relations(self, text: str,
                           known_entities: Optional[Set[str]] = None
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

        self._extract_count += 1
        return relations

    def extract_from_structured(self, data: Dict[str, Any]
                                 ) -> List[Tuple[str, str, str, str, float]]:
        """从结构化数据(如天网感知结果)中抽取关系"""
        relations = []
        if "objects" in data:
            for obj in data.get("objects", []):
                if "name" in obj:
                    if "bbox" in obj:
                        relations.append((
                            obj["name"], "has_position",
                            str(obj["bbox"][:2]), "tianwang", 0.65))
                    if "color" in obj:
                        relations.append((
                            obj["name"], "has_attribute",
                            obj["color"], "tianwang", 0.7))
        if "scene" in data:
            for obj in data.get("objects", []):
                if "name" in obj and data["scene"]:
                    relations.append((
                        obj["name"], "located_in",
                        data["scene"], "tianwang", 0.6))
        return relations

    def get_stats(self) -> Dict[str, Any]:
        return {
            "extract_count": self._extract_count,
            "entity_count": self._entity_count,
        }
