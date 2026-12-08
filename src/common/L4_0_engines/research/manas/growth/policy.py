
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.research.manas_growth_types import GrowthPolicyConfig
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GrowthEvent:
    event_id: str = ""
    event_type: str = ""
    reason: str = ""
    new_neuron_ids: List[int] = field(default_factory=list)
    layer: int = 0
    pre_growth_state: Dict[str, Any] = field(default_factory=dict)
    post_growth_state: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "type": self.event_type,
            "reason": self.reason[:80],
            "neurons": len(self.new_neuron_ids),
            "layer": self.layer,
            "neurons_before": self.pre_growth_state.get("n_neurons", 0),
            "neurons_after": self.post_growth_state.get("n_neurons", 0),
        }


class ManasGrowthPolicy(BaseModule):

    def __init__(self, neural_core: Any = None,
                   config: GrowthPolicyConfig = None):
        self._core = neural_core
        self.config = config or GrowthPolicyConfig()

        self._growth_events: List[GrowthEvent] = []
        self._event_counter = 0
        self._total_growths = 0
        self._total_prunes = 0

    def should_grow(self, loss: float, novelty: float,
                      activated_ids: List[int] = None) -> Dict[str, Any]:
        signals = 0
        reasons: List[str] = []

        if loss > self.config.loss_threshold:
            signals += 1
            reasons.append(f"高损失 ({loss:.3f} > {self.config.loss_threshold})")

        if novelty > self.config.novelty_threshold:
            signals += 1
            reasons.append(f"高新颖度 ({novelty:.3f} > {self.config.novelty_threshold})")

        activated = activated_ids or []
        if len(activated) < self.config.activation_threshold:
            signals += 1
            reasons.append(f"低激活 ({len(activated)} < {self.config.activation_threshold})")

        should = signals >= 2
        n_to_grow = min(signals, self.config.max_growth_per_step)

        return {
            "should_grow": should,
            "signals": signals,
            "reasons": reasons,
            "n_to_grow": n_to_grow,
            "novelty": round(novelty, 3),
            "loss": round(loss, 3),
            "activated_count": len(activated),
        }

    def grow(self, layer: int = 0, n_neurons: int = 1,
               reason: str = "") -> GrowthEvent:
        self._event_counter += 1
        self._total_growths += 1
        eid = f"grow_{self._event_counter}"

        pre_state = self._snapshot_state()
        new_ids: List[int] = []

        for i in range(n_neurons):
            if self._core:
                input_dim = self._core._count_neurons(layer - 1) if layer > 0 else self._core.input_dim
                weights = np.random.randn(input_dim) * 0.02
                nid = self._core._add_neuron(layer, weights)
                if nid >= 0:
                    new_ids.append(nid)
                    neuron = self._core._layers[layer][-1]
                    neuron.importance = 0.3
                    neuron.source = f"auto_growth_{self._event_counter}"

        post_state = self._snapshot_state()

        event = GrowthEvent(
            event_id=eid, event_type="growth",
            reason=reason,
            new_neuron_ids=new_ids, layer=layer,
            pre_growth_state=pre_state, post_growth_state=post_state,
            timestamp=time.time(),
        )
        self._growth_events.append(event)
        return event

    def grow_chunk_neurons(self, n_chunks: int,
                              source: str = "",
                              layer: int = 0) -> GrowthEvent:
        self._event_counter += 1
        self._total_growths += 1
        eid = f"chunk_{self._event_counter}"

        pre_state = self._snapshot_state()
        new_ids: List[int] = []

        for i in range(min(n_chunks, self.config.max_growth_per_step)):
            if self._core:
                input_dim = self._core.input_dim
                weights = np.random.randn(input_dim) * 0.01
                nid = self._core._add_neuron(layer, weights)
                if nid >= 0:
                    new_ids.append(nid)
                    neuron = self._core._layers[layer][-1]
                    neuron.source = source
                    neuron.is_source_anchor = True
                    neuron.importance = 0.5
                    neuron.protection = 0

        post_state = self._snapshot_state()

        event = GrowthEvent(
            event_id=eid, event_type="chunk_growth",
            reason=f"分块神经元 (source={source[:40]})",
            new_neuron_ids=new_ids, layer=layer,
            pre_growth_state=pre_state, post_growth_state=post_state,
            timestamp=time.time(),
        )
        self._growth_events.append(event)
        return event

    def should_protect(self, neuron: Any) -> bool:
        if not self.config.protect_frequent_neurons:
            return False
        if neuron is None:
            return False
        return getattr(neuron, 'activation_count', 0) >= self.config.protection_threshold

    def apply_protection(self, force_check: bool = False):
        if not self._core:
            return

        for layer_idx, layer_neurons in self._core._layers.items():
            for neuron in layer_neurons:
                if self.should_protect(neuron):
                    current = getattr(neuron, 'protection', 0)
                    if current < 1:
                        neuron.protection = 1
                if neuron.importance < self.config.min_neuron_importance:
                    neuron.protection = 0

    def compute_novelty(self, tokens: List[str],
                           source: str = "") -> float:
        if not self._core or not hasattr(self._core, '_vocabulary'):
            return 1.0

        vocab = self._core._vocabulary
        new_tokens = sum(1 for t in tokens if t not in vocab)

        source_novelty = 0.0
        if source and hasattr(self._core, '_source_anchors') and \
           source not in self._core._source_anchors:
            source_novelty = 0.3

        token_novelty = new_tokens / max(len(tokens), 1)
        return min(1.0, token_novelty + source_novelty)

    def _snapshot_state(self) -> Dict[str, Any]:
        if self._core:
            state = self._core.inspect()
            return state.to_dict()
        return {"n_neurons": 0}

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_growths": self._total_growths,
            "total_prunes": self._total_prunes,
            "growth_events": len(self._growth_events),
            "config": {
                "novelty_threshold": self.config.novelty_threshold,
                "loss_threshold": self.config.loss_threshold,
                "activation_threshold": self.config.activation_threshold,
                "max_per_step": self.config.max_growth_per_step,
                "chunk_enabled": self.config.chunk_neurons_enabled,
                "protect_frequent": self.config.protect_frequent_neurons,
            },
            "recent_events": [
                e.to_dict() for e in self._growth_events[-5:]
            ],
        }


__all__ = [
    "ManasGrowthPolicy",
    "GrowthEvent",
    "GrowthPolicyConfig",
]
