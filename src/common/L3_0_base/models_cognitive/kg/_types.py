# -*- coding: utf-8 -*-
from __future__ import annotations
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class KGSliceStatus(Enum):
    ACTIVE = "active"
    FROZEN = "frozen"
    CORRUPTED = "corrupted"
    RESTORED = "restored"


class QueryMode(Enum):
    CURRENT = "current"
    TIME_POINT = "time_point"
    DECAY_AVG = "decay_avg"
    DIFF = "diff"


@dataclass
class KGSlice:
    slice_id: str
    status: KGSliceStatus = KGSliceStatus.ACTIVE
    start_time: float = 0.0
    end_time: float = 0.0
    node_count: int = 0
    edge_count: int = 0
    data_file: str = ""
    checksum: str = ""
    prev_slice_id: Optional[str] = None
    weight_snapshot_id: Optional[str] = None
    label: str = ""
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0

    def __post_init__(self):
        if self.created_at == 0.0:
            self.created_at = time.time()
        if self.end_time == 0.0:
            self.end_time = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slice_id": self.slice_id,
            "status": self.status.value,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "data_file": self.data_file,
            "checksum": self.checksum,
            "prev_slice_id": self.prev_slice_id,
            "weight_snapshot_id": self.weight_snapshot_id,
            "label": self.label,
            "tags": json.dumps(self.tags),
            "metadata": json.dumps(self.metadata, ensure_ascii=False),
            "created_at": self.created_at,
        }
