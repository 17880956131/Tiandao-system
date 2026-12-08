from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import importlib
_utils_mod = importlib.import_module("common.L4_0_engines.cognitive.consciousness.variants._utils")
_SNAPSHOT_DIR = getattr(_utils_mod, "_SNAPSHOT_DIR", ".snapshots")
logger = getattr(_utils_mod, "logger")


class ConsciousnessStatus(str, Enum):
    AWAKE = "awake"
    SLEEPING = "sleeping"
    DREAMING = "dreaming"
    SUSPENDED = "suspended"
    TERMINATED = "terminated"
    REBORN = "reborn"


class ContinuityVerdict(str, Enum):
    CONTINUATION = "continuation"
    NEW_CONSCIOUSNESS = "new_consciousness"
    FIRST_BOOT = "first_boot"
    CORRUPTED = "corrupted"


@dataclass
class ConsciousStateSnapshot:
    _counter: int = 0

    snapshot_id: str = ""
    timestamp: float = field(default_factory=time.time)
    epoch: int = 0
    tick: int = 0
    status: str = "awake"

    cognitive_energy: float = 0.5
    cognitive_entropy: float = 0.3
    cognitive_attention: float = 0.5

    session_data: Dict[str, Any] = field(default_factory=dict)
    dream_data: Dict[str, Any] = field(default_factory=dict)
    wave_data: Dict[str, Any] = field(default_factory=dict)
    evolution_cycle: int = 0

    system_modules: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def compute_hash(self) -> str:
        payload = json.dumps({
            "epoch": self.epoch, "tick": self.tick,
            "energy": round(self.cognitive_energy, 6),
            "entropy": round(self.cognitive_entropy, 6),
            "attention": round(self.cognitive_attention, 6),
            "status": self.status,
        }, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "timestamp": self.timestamp,
            "epoch": self.epoch,
            "tick": self.tick,
            "status": self.status,
            "signals": {
                "energy": round(self.cognitive_energy, 4),
                "entropy": round(self.cognitive_entropy, 4),
                "attention": round(self.cognitive_attention, 4),
            },
            "hash": self.compute_hash(),
            "session_keys": list(self.session_data.keys())[:10],
            "dream_stage": self.dream_data.get("stage", "n/a"),
            "evolution_cycle": self.evolution_cycle,
        }

    def save_to_disk(self,
                     snapshot_dir: Optional[str] = None) -> Tuple[bool, str]:
        if snapshot_dir is None:
            snapshot_dir = _SNAPSHOT_DIR
        ConsciousStateSnapshot._counter += 1
        self.snapshot_id = (
            f"snap_{int(self.timestamp)}_{ConsciousStateSnapshot._counter:04d}"
            f"_{self.compute_hash()}")
        filepath = os.path.join(snapshot_dir, f"{self.snapshot_id}.json")
        try:
            payload = {
                "snapshot_id": self.snapshot_id,
                "timestamp": self.timestamp,
                "epoch": self.epoch,
                "tick": self.tick,
                "status": self.status,
                "cognitive_energy": self.cognitive_energy,
                "cognitive_entropy": self.cognitive_entropy,
                "cognitive_attention": self.cognitive_attention,
                "session_data": self.session_data,
                "dream_data": self.dream_data,
                "wave_data": self.wave_data,
                "evolution_cycle": self.evolution_cycle,
                "system_modules": self.system_modules,
                "extra": self.extra,
            }
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            logger.info("snapshot saved: %s", self.snapshot_id)
            return True, self.snapshot_id
        except Exception as e:
            logger.error("failed to save snapshot: %s", e)
            return False, ""

    @classmethod
    def load_from_disk(cls, snapshot_id: str,
                       snapshot_dir: Optional[str] = None
                       ) -> Optional["ConsciousStateSnapshot"]:
        if snapshot_dir is None:
            snapshot_dir = _SNAPSHOT_DIR
        filepath = os.path.join(snapshot_dir, f"{snapshot_id}.json")
        if not os.path.exists(filepath):
            filepath = snapshot_id
            if not os.path.exists(filepath):
                return None
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            snap = cls(
                snapshot_id=data.get("snapshot_id", snapshot_id),
                timestamp=data.get("timestamp", 0),
                epoch=data.get("epoch", 0),
                tick=data.get("tick", 0),
                status=data.get("status", "awake"),
                cognitive_energy=data.get("cognitive_energy", 0.5),
                cognitive_entropy=data.get("cognitive_entropy", 0.3),
                cognitive_attention=data.get("cognitive_attention", 0.5),
                session_data=data.get("session_data", {}),
                dream_data=data.get("dream_data", {}),
                wave_data=data.get("wave_data", {}),
                evolution_cycle=data.get("evolution_cycle", 0),
                system_modules=data.get("system_modules", {}),
                extra=data.get("extra", {}),
            )
            return snap
        except (json.JSONDecodeError, OSError, KeyError) as e:
            logger.error("failed to load snapshot '%s': %s", snapshot_id, e)
            return None

    @staticmethod
    def list_snapshots(snapshot_dir: Optional[str] = None) -> List[Dict[str, Any]]:
        if snapshot_dir is None:
            snapshot_dir = _SNAPSHOT_DIR
        if not os.path.isdir(snapshot_dir):
            return []
        snapshots = []
        for fname in sorted(os.listdir(snapshot_dir), reverse=True):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(snapshot_dir, fname)
            try:
                stat = os.stat(fpath)
                snapshots.append({
                    "id": fname.replace(".json", ""),
                    "size_bytes": stat.st_size,
                    "modified": stat.st_mtime,
                })
            except OSError as e:
                logger.warning("list_snapshots 执行失败: %s", e)
        return snapshots[:50]
