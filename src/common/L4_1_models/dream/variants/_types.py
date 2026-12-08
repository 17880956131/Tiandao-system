from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class DreamPhase(Enum):
    LIGHT = "light"
    REM = "rem"
    DEEP = "deep"


@dataclass
class MemoryCandidate:
    candidate_id: str = ""
    content: str = ""
    source: str = ""
    tags: List[str] = field(default_factory=list)
    recall_count: int = 0
    recall_quality: float = 0.0
    unique_queries: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    multi_day_count: int = 0
    concept_density: float = 0.0

    phases: Dict[str, float] = field(default_factory=dict)
    light_signal: float = 0.0
    rem_signal: float = 0.0
    light_score: float = 0.0
    rem_score: float = 0.0
    deep_score: float = 0.0
    final_score: float = 0.0
    promoted: bool = False

    def to_dict(self) -> Dict:
        return {
            "id": self.candidate_id[:12], "source": self.source[:30],
            "tags": self.tags[:5],
            "recalls": self.recall_count, "quality": round(self.recall_quality, 3),
            "queries": self.unique_queries, "multi_day": self.multi_day_count,
            "concept": round(self.concept_density, 3),
            "phase_scores": {
                "light": round(self.light_score, 3),
                "rem": round(self.rem_score, 3),
                "deep": round(self.deep_score, 3),
            },
            "final": round(self.final_score, 3),
            "promoted": self.promoted,
        }


@dataclass
class PhaseSignal:
    phase: DreamPhase
    timestamp: float = 0.0
    candidates_processed: int = 0
    candidates_promoted: int = 0
    de_duplicated: int = 0
    theme_extracted: int = 0
    signal_boost: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "phase": self.phase.value,
            "ts": self.timestamp,
            "processed": self.candidates_processed,
            "promoted": self.candidates_promoted,
            "deduped": self.de_duplicated,
            "themes": self.theme_extracted,
            "boost": round(self.signal_boost, 3),
        }
