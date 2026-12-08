# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class WeightInfo:
    name: str
    path: str
    size_mb: float
    mAP: float
    family: str
    tier: str
    hash_sha256: str = ""
    loaded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "path": self.path,
            "size_mb": round(self.size_mb, 1), "mAP": self.mAP,
            "family": self.family, "tier": self.tier,
            "hash": self.hash_sha256[:12], "loaded": self.loaded,
        }
