# -*- coding: utf-8 -*-
"""知识图谱自构建 - 类型定义

包含: KGEntity、KGRelation
[KG类型整合 2026-08-30] RelationType 已统一到 kg/relation_types.py，此处导入别名
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

# [KG类型整合] 统一关系类型枚举，从权威定义导入
from common.L1_0_definitions.types.kg.relation_types import (
    KGRelationType,
    RelationType,
    KgRelationType,
)


@dataclass
class KGEntity:
    id: str
    name: str
    entity_type: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    confidence: float = 1.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    source: str = "system"

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id, "name": self.name, "type": self.entity_type,
            "attributes": self.attributes, "confidence": self.confidence,
            "created_at": self.created_at, "updated_at": self.updated_at,
            "source": self.source,
        }
        if self.embedding is not None:
            d["embedding"] = self.embedding.tolist()
        return d

    @staticmethod
    def from_dict(name_or_id: str, data: Dict[str, Any]) -> "KGEntity":
        emb = data.get("embedding")
        if emb is not None and not isinstance(emb, np.ndarray):
            emb = np.array(emb, dtype=np.float32)
        return KGEntity(
            id=data.get("id", name_or_id),
            name=data.get("name", name_or_id),
            entity_type=data.get("type", data.get("entity_type", "")),
            attributes=data.get("attributes", data.get("attrs", {})),
            embedding=emb,
            confidence=data.get("confidence", 1.0),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
            source=data.get("source", "system"),
        )


@dataclass
class KGRelation:
    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    source: str = "system"
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.subject, self.predicate, self.object)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject, "predicate": self.predicate,
            "object": self.object, "confidence": self.confidence,
            "source": self.source, "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "KGRelation":
        return KGRelation(
            subject=data["subject"], predicate=data["predicate"],
            object=data["object"], confidence=data.get("confidence", 1.0),
            source=data.get("source", "system"),
            timestamp=data.get("timestamp", time.time()),
            metadata=data.get("metadata", {}),
        )
