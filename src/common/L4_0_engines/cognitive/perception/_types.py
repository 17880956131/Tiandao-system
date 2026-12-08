# -*- coding: utf-8 -*-
"""火种源类型定义"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple


from common.L1_0_definitions.types.unified.storage.types import SyncStrategy


class CheckpointStatus(str, Enum):
    LOCAL_ONLY = "local_only"
    UPLOADING = "uploading"
    UPLOADED = "uploaded"
    DELETED = "deleted"
    FAILED = "failed"


class OfflineEntryType(str, Enum):
    WEIGHT_DELTA = "weight_delta"
    MATRIX_DELTA = "matrix_delta"
    EXPERIENCE = "experience"
    CHECKPOINT = "checkpoint"


@dataclass
class WeightCheckpointMeta:
    checkpoint_id: str
    name: str
    version: int
    created_at: float
    size_bytes: int
    status: CheckpointStatus = CheckpointStatus.LOCAL_ONLY
    upload_timestamp: Optional[float] = None
    checksum: str = ""
    delta_from_previous: Optional[str] = None
    delta_size_bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "name": self.name,
            "version": self.version,
            "size_bytes": self.size_bytes,
            "status": self.status.value,
            "created_at": self.created_at,
            "checksum": self.checksum,
            "delta_size": self.delta_size_bytes,
        }


@dataclass
class DeltaPackageTypes:
    package_id: str
    base_version: int
    target_version: int
    delta_data: bytes
    delta_shape: Tuple[int, ...]
    changed_ratio: float
    compressed: bool = False
    size_bytes: int = 0
    checksum: str = ""

    def __post_init__(self):
        self.size_bytes = len(self.delta_data)
        if not self.checksum:
            self.checksum = hashlib.sha256(self.delta_data).hexdigest()[:16]


@dataclass
class OfflineEntry:
    entry_id: str
    entry_type: OfflineEntryType
    payload: bytes
    carrier_id: str
    tick: int
    timestamp: float
    attempts: int = 0
    max_retries: int = 5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "type": self.entry_type.value,
            "size": len(self.payload),
            "carrier_id": self.carrier_id,
            "tick": self.tick,
            "attempts": self.attempts,
        }


# [修复 2026-08-17 代码内部死引用专项] DeltaPackage 兼容别名（实际类为 DeltaPackageTypes，fire_source 引用旧名）
DeltaPackage = DeltaPackageTypes
