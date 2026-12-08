# -*- coding: utf-8 -*-
"""概念投影类型定义 — L1 定义层版本

从 L4_0_engines.cognitive.concepts.concept_projector 下沉的纯类型:
  ConceptAttribute / TemporalState (dataclass)

注: ProjectedConcept 因含业务方法(is_mature/describe)保留原位。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List


@dataclass
class ConceptAttribute:
    """概念的一个属性。例: name="颜色", value="红色", confidence=0.85"""
    name: str
    value: str
    confidence: float = 1.0
    source: str = "default"


@dataclass
class TemporalState:
    """概念在某一时刻的状态。例: t=0, state="完整", weight=0.8"""
    t: int
    state: str
    weight: float
    active_attributes: List[str] = field(default_factory=list)
    predicted_next: str = ""


__all__ = [
    "ConceptAttribute",
    "TemporalState",
]
