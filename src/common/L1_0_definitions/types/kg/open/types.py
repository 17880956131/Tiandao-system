# -*- coding: utf-8 -*-
"""KG开放生成器类型定义 — L1 定义层版本"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

# [KG类型整合 2026-08-30] 统一关系类型枚举，从权威定义导入，消除重复定义
from common.L1_0_definitions.types.kg.relation_types import CanonicalRelation


@dataclass
class ExtractedFragment:
    """提取的片段"""
    text: str
    entity: str
    relation_hint: str
    value: str
    confidence: float = 0.5
    source_sentence: str = ""


@dataclass
class CanonicalizedTriple:
    """规范化三元组"""
    subject: str
    predicate: str
    object: str
    confidence: float
    evidence: str
    source: str = "open_generator"


@dataclass
class GenerateSession:
    """生成会话"""
    entity: str
    input_text: str
    fragments: List[ExtractedFragment] = field(default_factory=list)
    canon_triples: List[CanonicalizedTriple] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "entity": self.entity,
            "text_len": len(self.input_text),
            "fragments": len(self.fragments),
            "triples": len(self.canon_triples),
            "elapsed_ms": round((time.time() - self.started_at) * 1000),
        }


__all__ = [
    "CanonicalRelation",
    "ExtractedFragment",
    "CanonicalizedTriple",
    "GenerateSession",
]
