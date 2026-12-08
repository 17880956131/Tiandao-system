# -*- coding: utf-8 -*-
"""CandidateFact — 候选事实数据模型

从 kg_learner.py 提取，打破 kg_learner ↔ kg_active_explorer ↔ kg_open_generator 三件套循环依赖。
原始定义位置：kg_learner.py L47-70（2026-06-26 迁移至此）
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class CandidateFact:
    """候选事实 — 待确认"""
    entity: str
    attribute: str
    value: Any
    source: str            # "web" | "inference" | "correction"
    confidence: float      # 0..1
    evidence: str = ""     # 来源证据 (URL/摘要)
    created_at: float = field(default_factory=time.time)
    confirmed: bool = False

    def to_dict(self) -> Dict:
        return {
            "entity": self.entity, "attribute": self.attribute,
            "value": self.value, "source": self.source,
            "confidence": self.confidence, "evidence": self.evidence,
            "created_at": self.created_at, "confirmed": self.confirmed,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> CandidateFact:
        return cls(**{k: d[k] for k in [
            "entity", "attribute", "value", "source", "confidence",
            "evidence", "created_at", "confirmed"] if k in d})


__all__ = ["CandidateFact"]
