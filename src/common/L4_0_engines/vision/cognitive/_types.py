# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Any, List

import numpy as np


# ═══ 枚举与数据类 ═══

class DiscrepancyType(Enum):
    NONE = "none"
    VISUAL_ERROR = "visual_error"
    KG_OUTDATED = "kg_outdated"
    NEW_CONCEPT = "new_concept"
    WEB_CONFLICT = "web_conflict"
    ATTRIBUTE_MISMATCH = "attribute_mismatch"


class CorrectionAction(Enum):
    NONE = "none"
    UPDATE_TRIPLE_CONFIDENCE = "update_triple_confidence"
    ADD_NEW_TRIPLE = "add_new_triple"
    CREATE_ENTITY = "create_entity"
    LOWER_WEB_WEIGHT = "lower_web_weight"
    RECORD_TRAINING_SAMPLE = "record_training_sample"
    EVOLVE_DETECTION_THRESHOLD = "evolve_detection_threshold"


@dataclass
class AlignedSource:
    source_type: str
    entity_name: str
    attributes: Dict[str, Any]
    confidence: float
    embedding: np.ndarray
    raw_data: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source_type,
            "entity": self.entity_name,
            "attributes": self.attributes,
            "confidence": round(self.confidence, 4),
            "embedding_norm": round(float(np.linalg.norm(self.embedding)), 4),
        }


@dataclass
class Discrepancy:
    type: DiscrepancyType
    source_a: str
    source_b: str
    attribute: str
    value_a: Any
    value_b: Any
    severity: float
    action: CorrectionAction
    suggestion: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value,
            "source_a": self.source_a, "source_b": self.source_b,
            "attribute": self.attribute,
            "value_a": str(self.value_a), "value_b": str(self.value_b),
            "severity": round(self.severity, 4),
            "action": self.action.value,
            "suggestion": self.suggestion,
        }


@dataclass
class ClosedLoopResult:
    detections: List[Dict[str, Any]]
    aligned_sources: List[AlignedSource]
    discrepancies: List[Discrepancy]
    corrections: List[Dict[str, Any]]
    cognitive_state: Dict[str, Any]
    learning_events: int
    time_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detections": len(self.detections),
            "aligned_sources": len(self.aligned_sources),
            "discrepancies": len(self.discrepancies),
            "corrections": len(self.corrections),
            "cognitive": self.cognitive_state,
            "learning_events": self.learning_events,
            "time_ms": round(self.time_ms, 1),
        }
