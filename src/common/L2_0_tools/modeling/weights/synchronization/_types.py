from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class SyncMode(Enum):
    COPY = "copy"
    MERGE = "merge"
    ALIGN = "align"


@dataclass
class SyncEvent:
    event_id: str = ""
    source_module: str = ""
    target_module: str = ""
    mode: SyncMode = SyncMode.COPY
    alpha: float = 1.0
    keys_synced: int = 0
    keys_skipped: int = 0
    keys_aligned: int = 0
    timestamp: float = 0.0
    snapshot_before: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "source": self.source_module,
            "target": self.target_module,
            "mode": self.mode.value,
            "alpha": self.alpha,
            "synced": self.keys_synced,
            "skipped": self.keys_skipped,
            "aligned": self.keys_aligned,
            "timestamp": self.timestamp,
        }


@dataclass
class ModuleWeightNamespace:
    module_id: str = ""
    weights: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    version: int = 1
    frozen_keys: set = field(default_factory=set)

    def snapshot(self) -> Dict[str, Any]:
        return {k: v.copy() for k, v in self.weights.items()}

    def checksum(self) -> str:
        h = hashlib.md5()
        for k in sorted(self.weights.keys()):
            h.update(k.encode())
            h.update(self.weights[k].tobytes()[:1024])
        return h.hexdigest()[:16]
