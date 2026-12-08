# -*- coding: utf-8 -*-
"""
概念标签数据类型 — L1 定义层版本

[架构修复 2026-08-30] 原定义在 L4_0_engines/cognitive/integrations/bridges/concept/label.py，
导致 L1 types/concept/label_types.py 反向依赖 L4，违反架构分层原则，
且 kg 模块导入因此变慢（1.8秒）。现将纯数据类型 ConceptLabels 下沉到 L1。

L4 的 ConceptLabelRegistry/ChineseLabelLearner/ChineseConceptBridge 仍保留在 L4，
它们从 L1 导入 ConceptLabels 数据类型。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class ConceptLabels:
    """一个概念的多语种标签集合

    核心理念: 概念与语言标签解耦。
      认知矩阵存储通用内部表征 (频率波动/能量/熵)
      自然语言只是这些内部表征的外部标签
      学会概念后, 中文/英文/任意语言只需学习标签映射

    这是纯数据类型，不包含任何业务逻辑，可安全用于 L1-L6 各层。
    """

    concept_id: str
    chinese_labels: List[str] = field(default_factory=list)
    english_labels: List[str] = field(default_factory=list)
    other_labels: Dict[str, List[str]] = field(default_factory=dict)
    chinese_aliases: List[str] = field(default_factory=list)
    english_aliases: List[str] = field(default_factory=list)
    category: str = "object"
    attributes: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    confidence: float = 1.0
    learned_via_interaction: bool = False
    first_seen: float = field(default_factory=time.time)
    times_used: int = 0

    def primary_chinese(self) -> str:
        return self.chinese_labels[0] if self.chinese_labels else self.concept_id

    def primary_english(self) -> str:
        return self.english_labels[0] if self.english_labels else self.concept_id

    def all_labels(self) -> List[str]:
        result = list(self.chinese_labels) + list(self.chinese_aliases)
        result += list(self.english_labels) + list(self.english_aliases)
        for labels in self.other_labels.values():
            result.extend(labels)
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "chinese": self.chinese_labels,
            "english": self.english_labels,
            "category": self.category,
            "confidence": self.confidence,
            "learned_via_interaction": self.learned_via_interaction,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "ConceptLabels":
        """从字典反序列化（L1 新增，原 L4 版本无此方法）"""
        return ConceptLabels(
            concept_id=data.get("concept_id", ""),
            chinese_labels=data.get("chinese", data.get("chinese_labels", [])),
            english_labels=data.get("english", data.get("english_labels", [])),
            other_labels=data.get("other_labels", {}),
            chinese_aliases=data.get("chinese_aliases", []),
            english_aliases=data.get("english_aliases", []),
            category=data.get("category", "object"),
            attributes=data.get("attributes", {}),
            confidence=data.get("confidence", 1.0),
            learned_via_interaction=data.get("learned_via_interaction", False),
            first_seen=data.get("first_seen", time.time()),
            times_used=data.get("times_used", 0),
        )


__all__ = ["ConceptLabels"]
