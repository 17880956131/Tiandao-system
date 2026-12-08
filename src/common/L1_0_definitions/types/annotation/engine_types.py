# -*- coding: utf-8 -*-
"""标注引擎类型定义 — 枚举与数据类"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, List, Tuple, Optional


class AnnotationStatus(Enum):
    RAW = "raw"
    REVIEW = "review"
    VERIFIED = "verified"
    ARCHIVED = "archived"


class AnnotationType(Enum):
    POINT = "point"
    LINE = "line"
    NET = "net"


@dataclass
class AnnotationPoint:
    point_id: str
    sample_type: str
    label: str
    confidence: float
    attributes: Dict[str, Any]
    bbox: Optional[Tuple[float, ...]] = None
    source: str = "auto"
    status: AnnotationStatus = AnnotationStatus.RAW
    timestamp: float = 0.0
    reviewed_by: str = ""
    corrections: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "point_id": self.point_id, "sample_type": self.sample_type,
            "label": self.label, "confidence": round(self.confidence, 4),
            "attributes": self.attributes,
            "bbox": list(self.bbox) if self.bbox else None,
            "source": self.source, "status": self.status.value,
            "timestamp": self.timestamp, "reviewed_by": self.reviewed_by,
            "corrections": self.corrections,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> AnnotationPoint:
        return cls(
            point_id=d["point_id"],
            sample_type=d.get("sample_type", "image"),
            label=d["label"],
            confidence=d["confidence"],
            attributes=d.get("attributes", {}),
            bbox=tuple(d["bbox"]) if d.get("bbox") else None,
            source=d.get("source", "auto"),
            status=AnnotationStatus(d.get("status", "raw")),
            timestamp=d.get("timestamp", 0.0),
            reviewed_by=d.get("reviewed_by", ""),
            corrections=d.get("corrections", []),
        )


@dataclass
class AnnotationLine:
    line_id: str
    points: List[str]
    entity_name: str
    line_type: str
    start_time: float
    end_time: float
    attributes: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "line_id": self.line_id,
            "points": self.points,
            "entity_name": self.entity_name,
            "line_type": self.line_type,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "attributes": self.attributes,
        }


@dataclass
class AnnotationNet:
    net_id: str
    triples: List[Tuple[str, str, str]]
    source_lines: List[str]
    confidence: float
    induction_method: str
    timestamp: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "net_id": self.net_id,
            "triples": [list(t) for t in self.triples],
            "source_lines": self.source_lines,
            "confidence": round(self.confidence, 4),
            "induction_method": self.induction_method,
            "timestamp": self.timestamp,
        }
