# -*- coding: utf-8 -*-
"""马尔可夫链+CPU分支预测 共享数据类型"""


from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from common.L1_0_definitions.types.cognitive.markov_types import SpeculativeCheckpoint


from common.L1_0_definitions.types.markov_types import StateSignature


def create_signature(attention: np.ndarray,
                      energy: Optional[np.ndarray],
                      state_id: int,
                      confidence: float,
                      ts: float = None) -> StateSignature:
    return StateSignature(
        state_id=state_id,
        attention_vector=attention.copy() if hasattr(attention, "copy") else np.array(attention),
        energy_spectrum=energy.copy() if energy is not None and hasattr(energy, "copy") else energy,
        confidence=confidence,
        timestamp=ts or time.time(),
    )


def export_integration_state(discretizer, markov, matrix,
                              prior: float, feedback: float) -> Dict[str, Any]:
    return {
        "num_states": discretizer.num_states,
        "embedding_dim": discretizer.embedding_dim,
        "cluster_centers": discretizer.cluster_centers,
        "trans_counts": markov.trans_counts,
        "cognitive_matrix": matrix,
        "prior_strength": prior,
        "feedback_weight": feedback,
    }


@dataclass
class PredictionResult:
    taken: bool
    confidence: float
    source: str
    target_state_id: int = -1
    target_vector: Optional[np.ndarray] = None
    corrected: 'Any' = None
    error: 'Any' = None
    metadata: 'Any' = None
    predicted: 'Any' = None

    def to_dict(self) -> dict:
        return {
            "taken": self.taken, "confidence": self.confidence,
            "source": self.source, "target_state_id": self.target_state_id,
        }



