
from __future__ import annotations

from common.L3_0_base import BaseModule
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.desktop.task_builder.ponytail.filter import (
    PonytailIntensity,
    TiangongPonytailFilter,
)

logger = logging.getLogger(__name__)


@dataclass
class CognitiveSnapshot:
    timestamp: float = 0.0
    energy: float = 0.5
    entropy: float = 0.5
    attention: float = 0.5
    purity: float = 0.5
    coherence: float = 0.5
    emotional_valence: float = 0.0
    cognitive_load: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "energy": round(self.energy, 2),
            "entropy": round(self.entropy, 2),
            "attention": round(self.attention, 2),
            "purity": round(self.purity, 2),
            "coherence": round(self.coherence, 2),
            "valence": round(self.emotional_valence, 2),
            "cognitive_load": round(self.cognitive_load, 2),
        }


@dataclass
class ModulationDecision:
    snapshot: CognitiveSnapshot
    new_intensity: str = "full"
    intensity_before: str = "full"
    reason: str = ""
    relaxed_rungs: List[int] = field(default_factory=list)
    strict_rungs: List[int] = field(default_factory=list)
    quality_tradeoff: float = 0.0
    timestamp: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "before": self.intensity_before,
            "after": self.new_intensity,
            "reason": self.reason,
            "relaxed": self.relaxed_rungs,
            "strict": self.strict_rungs,
            "tradeoff": round(self.quality_tradeoff, 3),
        }


class PonytailCognitiveModulator(BaseModule):

    HIGH_COGNITIVE_LOAD = 0.75
    LOW_COGNITIVE_LOAD = 0.30
    HIGH_ENTROPY = 0.70
    LOW_ENERGY = 0.30
    HIGH_COHERENCE = 0.70

    ULTRA_STATE = {
        "cognitive_load": (0.0, 0.25),
        "energy": (0.8, 1.1),
        "coherence": (0.8, 1.1),
        "entropy": (0.0, 0.3),
        "description": "认知空间极度干净, 能量充足 → ULTRA 极致精简",
    }

    FULL_STATE = {
        "cognitive_load": (0.2, 0.5),
        "energy": (0.5, 0.9),
        "coherence": (0.5, 0.9),
        "entropy": (0.2, 0.5),
        "description": "正常工作状态 → FULL 标准精简",
    }

    LITE_STATE = {
        "cognitive_load": (0.4, 0.7),
        "energy": (0.3, 0.6),
        "coherence": (0.3, 0.6),
        "entropy": (0.4, 0.7),
        "description": "认知负荷较高 → LITE 温和精简",
    }

    HIGH_LOAD_STATE = {
        "cognitive_load": (0.6, 1.1),
        "energy": (0.0, 0.4),
        "coherence": (0.0, 0.4),
        "entropy": (0.5, 1.1),
        "description": "认知过载/能量低/高熵 → 降低强度, 保留代码结构",
    }

    def __init__(self, ponytail_filter: Any = None,
                   default_intensity: str = "full",
                   smoothing_window: int = 5,
                   modulation_cooldown_ms: float = 5000.0):
        self._filter = ponytail_filter
        self.default_intensity = default_intensity
        self.smoothing_window = smoothing_window
        self.modulation_cooldown_ms = modulation_cooldown_ms

        self._cognitive_history: List[CognitiveSnapshot] = []
        self._modulation_history: List[ModulationDecision] = []
        self._last_modulation_time = 0.0

        if self._filter is None:
            self._filter = TiangongPonytailFilter()
        self._PonytailIntensity = PonytailIntensity

    def snapshot_cognitive_state(self, system: Any = None) -> CognitiveSnapshot:
        snapshot = CognitiveSnapshot(timestamp=time.time())

        if system:
            snapshot.energy = getattr(system, "energy", 0.5)
            snapshot.entropy = getattr(system, "entropy", 0.5)
            snapshot.attention = getattr(system, "attention", 0.5)
            snapshot.purity = getattr(system, "purity", 0.5)
            snapshot.coherence = getattr(system, "coherence", 0.5)
            snapshot.emotional_valence = getattr(system, "emotion", 0.0)

        snapshot.cognitive_load = 1.0 - (
            snapshot.energy * 0.3 +
            (1.0 - snapshot.entropy) * 0.3 +
            snapshot.attention * 0.2 +
            snapshot.coherence * 0.2
        )
        snapshot.cognitive_load = max(0.0, min(1.0, snapshot.cognitive_load))

        self._cognitive_history.append(snapshot)
        if len(self._cognitive_history) > 200:
            self._cognitive_history = self._cognitive_history[-200:]

        return snapshot

    def derive_intensity(self, snapshot: CognitiveSnapshot = None,
                           current_intensity: str = "full") -> ModulationDecision:
        if snapshot is None and self._cognitive_history:
            snapshot = self._cognitive_history[-1]
        if snapshot is None:
            snapshot = self.snapshot_cognitive_state()

        smoothed = self._smooth_state()
        cl = smoothed["cognitive_load"]
        energy = smoothed["energy"]
        entropy = smoothed["entropy"]
        coherence = smoothed["coherence"]

        decision = ModulationDecision(
            snapshot=snapshot,
            intensity_before=current_intensity,
            timestamp=time.time(),
        )

        if self._in_range(energy, self.ULTRA_STATE["energy"]) and \
           self._in_range(cl, self.ULTRA_STATE["cognitive_load"]) and \
           self._in_range(coherence, self.ULTRA_STATE["coherence"]):
            decision.new_intensity = "ultra"
            decision.reason = self.ULTRA_STATE["description"]
            decision.quality_tradeoff = 0.0

        elif self._in_range(cl, self.HIGH_LOAD_STATE["cognitive_load"]) and \
             (self._in_range(energy, self.HIGH_LOAD_STATE["energy"]) or
              self._in_range(entropy, self.HIGH_LOAD_STATE["entropy"])):
            decision.new_intensity = "lite"
            decision.reason = self.HIGH_LOAD_STATE["description"]
            decision.relaxed_rungs = [0, 1, 2]
            decision.quality_tradeoff = 0.3

        elif self._in_range(cl, self.LITE_STATE["cognitive_load"]) or \
             self._in_range(energy, self.LITE_STATE["energy"]):
            decision.new_intensity = "lite"
            decision.reason = self.LITE_STATE["description"]
            decision.relaxed_rungs = [0]
            decision.quality_tradeoff = 0.15

        else:
            decision.new_intensity = "full"
            decision.reason = self.FULL_STATE["description"]
            decision.quality_tradeoff = 0.0

        if self._filter:
            intensity_map = {
                "off": self._PonytailIntensity.OFF,
                "lite": self._PonytailIntensity.LITE,
                "full": self._PonytailIntensity.FULL,
                "ultra": self._PonytailIntensity.ULTRA,
            }
            self._filter.default_intensity = intensity_map.get(
                decision.new_intensity, self._PonytailIntensity.FULL,
            )

        self._modulation_history.append(decision)
        self._last_modulation_time = time.time()
        return decision

    def _smooth_state(self) -> Dict[str, float]:
        window = self._cognitive_history[-self.smoothing_window:]
        if not window:
            return {
                "cognitive_load": 0.5, "energy": 0.5,
                "entropy": 0.5, "coherence": 0.5,
            }
        return {
            "cognitive_load": np.mean([s.cognitive_load for s in window]),
            "energy": np.mean([s.energy for s in window]),
            "entropy": np.mean([s.entropy for s in window]),
            "coherence": np.mean([s.coherence for s in window]),
        }

    def _in_range(self, value: float, range_tuple: Tuple[float, float]) -> bool:
        lo, hi = range_tuple
        return lo <= value <= hi

    def filter_with_modulation(self, code: str, system: Any = None,
                                  task_id: str = "") -> Any:
        snapshot = self.snapshot_cognitive_state(system)

        now = time.time() * 1000
        cooldown_ok = (now - self._last_modulation_time) > self.modulation_cooldown_ms

        current = self.default_intensity
        if cooldown_ok:
            decision = self.derive_intensity(snapshot, current)
            current = decision.new_intensity

        if self._filter:
            intensity = getattr(
                self._PonytailIntensity, current.upper(),
                self._PonytailIntensity.FULL,
            )
            return self._filter.filter_code(
                code, task_id=task_id, intensity=intensity,
            )

        return None

    def get_modulation_state(self) -> Dict[str, Any]:
        smoothed = self._smooth_state()

        zone = "ultra"
        cl = smoothed["cognitive_load"]
        if cl > 0.7:
            zone = "high_load"
        elif cl > 0.5:
            zone = "lite"
        elif cl > 0.3:
            zone = "full"

        return {
            "smoothed_state": {
                k: round(v, 3) for k, v in smoothed.items()
            },
            "zone": zone,
            "default_intensity": self.default_intensity,
            "cooldown_remaining_ms": max(0, self.modulation_cooldown_ms - (
                time.time() * 1000 - self._last_modulation_time
            )),
            "modulation_count": len(self._modulation_history),
            "history": [
                m.to_dict() for m in self._modulation_history[-5:]
            ],
        }

    def get_statistics(self) -> Dict[str, Any]:
        return self.get_modulation_state()


__all__ = [
    "PonytailCognitiveModulator",
    "CognitiveSnapshot",
    "ModulationDecision",
]
