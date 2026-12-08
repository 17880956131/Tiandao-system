from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List

import numpy as np


class VocabConflictResolution(Enum):
    KEEP_EXISTING = "keep_existing"
    OVERWRITE = "overwrite"
    MERGE_EMBEDDINGS = "merge_embeddings"
    KEEP_BOTH = "keep_both"


class LicenseTier(Enum):
    OPEN = "open"
    RESEARCH = "research"
    COMMERCIAL = "commercial"
    RESTRICTED = "restricted"
    UNKNOWN = "unknown"


@dataclass
class ModelMeta:
    model_id: str
    source: str
    name: str
    license_tier: LicenseTier
    language: str
    vocab_size: int
    embed_dim: int
    weight_count: int
    weight_size_mb: float
    weight_mean: float
    weight_std: float
    extraction_date: float = field(default_factory=time.time)
    manifest_path: str = ""
    tags: List[str] = field(default_factory=list)


@dataclass
class SoftLabelBatch:
    batch_id: str
    source_model: str
    token_ids: List[int]
    soft_labels: np.ndarray
    temperature: float
    confidence: float
    token_count: int
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self):
        if isinstance(self.soft_labels, list):
            self.soft_labels = np.array(self.soft_labels, dtype=np.float32)
