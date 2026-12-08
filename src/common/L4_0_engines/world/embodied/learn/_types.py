from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SeenObject:
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    center: Tuple[float, float]
    area: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox,
            "center": self.center,
            "area": round(self.area, 2),
        }


@dataclass
class EmbodiedStep:
    phase: str
    status: str = "pending"
    duration_ms: float = 0.0
    output: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class EmbodiedTrace:
    start_time: str
    objects_seen: int = 0
    objects_learned: int = 0
    discrepancies_found: int = 0
    corrections_made: int = 0
    web_searches: int = 0
    kg_nodes: int = 0
    kg_edges: int = 0
    consciousness_energy: float = 0.0
    steps: List[EmbodiedStep] = field(default_factory=list)
    learned_labels: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_time": self.start_time,
            "objects_seen": self.objects_seen,
            "objects_learned": self.objects_learned,
            "discrepancies_found": self.discrepancies_found,
            "corrections_made": self.corrections_made,
            "web_searches": self.web_searches,
            "kg_nodes": self.kg_nodes,
            "kg_edges": self.kg_edges,
            "consciousness_energy": round(self.consciousness_energy, 4),
            "steps": [
                {"phase": s.phase, "status": s.status, "duration_ms": s.duration_ms,
                 "output_keys": list(s.output.keys()), "error": s.error}
                for s in self.steps
            ],
            "learned_labels": self.learned_labels,
        }
