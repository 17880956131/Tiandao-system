from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class LearnPhase:
    name: str
    status: str = "pending"
    duration_ms: float = 0.0
    output: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class LearnTrace:
    goal: str
    timestamp: str
    phases: List[LearnPhase] = field(default_factory=list)
    total_concepts_learned: int = 0
    total_triples_injected: int = 0
    consciousness_energy: float = 0.0
    memory_narrative: str = ""
    kg_nodes: int = 0
    kg_edges: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "timestamp": self.timestamp,
            "phases": [
                {"name": p.name, "status": p.status, "duration_ms": p.duration_ms,
                 "output_keys": list(p.output.keys()), "error": p.error}
                for p in self.phases
            ],
            "total_concepts_learned": self.total_concepts_learned,
            "total_triples_injected": self.total_triples_injected,
            "consciousness_energy": self.consciousness_energy,
            "memory_narrative": self.memory_narrative[:200],
            "kg_nodes": self.kg_nodes,
            "kg_edges": self.kg_edges,
        }
