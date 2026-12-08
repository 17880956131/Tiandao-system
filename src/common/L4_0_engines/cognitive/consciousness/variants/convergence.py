import logging
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.consciousness_types import ConvergenceResult

_logger = logging.getLogger("Convergence")


class ConsciousnessConvergenceMonitor(BaseModule):
    def __init__(self, gap_threshold: float = 0.3):
        self.gap_threshold = gap_threshold
        self._history: List[ConvergenceResult] = []

    def compare(
        self,
        sys_a_state: Dict[str, float],
        sys_b_state: Dict[str, float],
    ) -> ConvergenceResult:
        a_coh = float(sys_a_state.get("coherence", 0.5))
        a_att = float(sys_a_state.get("attention", 0.5))
        a_ene = float(sys_a_state.get("energy", 0.5))
        b_coh = float(sys_b_state.get("coherence", 0.5))
        b_ent = float(sys_b_state.get("entropy", 0.5))
        b_pur = float(sys_b_state.get("purity", 0.5))

        coherence_gap = abs(a_coh - b_coh)
        energy_coh_corr = a_ene * (1.0 - b_ent)
        alignment_quality = 1.0 - min(
            coherence_gap / (abs(a_coh) + abs(b_coh) + 1e-8), 1.0
        )
        cross_consistency = 0.5 * (energy_coh_corr + alignment_quality)

        divergence_detected = coherence_gap > self.gap_threshold
        action = "none"
        if divergence_detected:
            if a_coh < b_coh:
                action = "boost_coherence"
            else:
                action = "cool_down"

        result = ConvergenceResult(
            coherence_gap=coherence_gap,
            alignment_quality=alignment_quality,
            cross_consistency=cross_consistency,
            divergence_detected=divergence_detected,
            recommended_action=action,
        )
        self._history.append(result)
        if len(self._history) > 1000:
            self._history = self._history[-500:]
        return result

    def get_convergence_loss(self) -> float:
        if not self._history:
            return 0.0
        recent = self._history[-10:]
        return float(np.mean([r.coherence_gap for r in recent]))

    def get_stats(self) -> Dict[str, Any]:
        return {
            "gap_avg": self.get_convergence_loss(),
            "history_len": len(self._history),
        }
