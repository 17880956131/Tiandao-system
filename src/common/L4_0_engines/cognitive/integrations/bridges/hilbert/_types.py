# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class HilbertInjectionResult:
    coherence: float
    entropy: float
    purity: float
    lyapunov_v: float
    stability_factor: float
    decoherence_applied: bool
    renormalize_applied: bool
    born_top_concept: str
    born_top_probability: float
    dt_ms: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "coherence": round(self.coherence, 4),
            "entropy": round(self.entropy, 4),
            "purity": round(self.purity, 4),
            "lyapunov_v": round(self.lyapunov_v, 4),
            "stability_factor": round(self.stability_factor, 4),
            "decoherence_applied": self.decoherence_applied,
            "renormalize_applied": self.renormalize_applied,
            "born_top": self.born_top_concept,
            "born_prob": round(self.born_top_probability, 4),
            "dt_ms": round(self.dt_ms, 2),
        }
