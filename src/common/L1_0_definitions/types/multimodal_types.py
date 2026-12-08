"""多模态融合类型定义 — L1 定义层版本"""

from __future__ import annotations

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class ModalityType(Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    SENSOR = "sensor"
    CONCEPT = "concept"
    UNKNOWN = "unknown"
    IMU = 'IMU'
    OTHER = 'OTHER'
    TOUCH = 'TOUCH'
    VISUAL = 'VISUAL'


@dataclass
class MultimodalConceptNode:
    concept_id: str
    concept_name: str
    modality: ModalityType = ModalityType.UNKNOWN
    embedding: Optional[Any] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.5
