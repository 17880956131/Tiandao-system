from __future__ import annotations
from common.L3_0_base import BaseModule
import logging
from typing import Any, Callable, Dict, Optional


logger = logging.getLogger(__name__)


class CognitiveFitnessEvaluator(BaseModule):
    def __init__(self, cognitive_matrix: Optional[Any] = None):
        self._matrix = cognitive_matrix
        self._fallback_energy = 0.7
        self._fallback_entropy = 0.3
        self._fallback_attention = 0.5

    def get_consciousness_signal(self) -> Dict[str, float]:
        if self._matrix is None:
            return {
                'energy': self._fallback_energy,
                'entropy': self._fallback_entropy,
                'attention': self._fallback_attention,
            }
        try:
            if hasattr(self._matrix, 'get_consciousness_state'):
                return self._matrix.get_consciousness_state()
            if hasattr(self._matrix, 'get_state'):
                state = self._matrix.get_state()
                return {
                    'energy': state.get('energy', self._fallback_energy),
                    'entropy': state.get('entropy', self._fallback_entropy),
                    'attention': state.get('attention', self._fallback_attention),
                }
        except Exception as e:
            logger.debug("cognitive signal fallback: %s", e)

        energy = getattr(self._matrix, 'energy', self._fallback_energy)
        entropy = getattr(self._matrix, 'entropy', self._fallback_entropy)
        attention = getattr(self._matrix, 'attention', self._fallback_attention)
        return {
            'energy': float(energy),
            'entropy': float(entropy),
            'attention': float(attention),
        }

    def compute_cognitive_fitness(self, base_fitness: float,
                                   model_state: Dict[str, Any],
                                   signal: Optional[Dict[str, float]] = None
                                   ) -> Dict[str, Any]:
        if signal is None:
            signal = self.get_consciousness_signal()

        energy = signal.get('energy', 0.7)
        entropy = signal.get('entropy', 0.3)

        energy * 0.15
        entropy * 0.10

        layer_count = len([g for g in model_state.get('gene_sequence', [])
                          if isinstance(g, dict) and 'type' in g])
        complexity_penalty = 0.0
        if layer_count > 20:
            complexity_penalty = 0.05

        low_energy_threshold = 0.3
        if energy < low_energy_threshold:
            energy = low_energy_threshold + (energy - low_energy_threshold) * 0.3

        cognitive_fitness = (
            base_fitness
            + energy * 0.15
            - entropy * 0.10
            - complexity_penalty
        )
        cognitive_fitness = max(0.0, min(1.0, cognitive_fitness))

        return {
            'fitness': round(cognitive_fitness, 6),
            'base_fitness': base_fitness,
            'cognitive_delta': round(cognitive_fitness - base_fitness, 6),
            'signal': signal,
            'breakdown': {
                'stability_bonus': round(energy * 0.15, 4),
                'entropy_penalty': round(entropy * 0.10, 4),
                'complexity_penalty': round(complexity_penalty, 4),
            },
        }

    def make_cognitive_fitness_fn(self, base_fn: Callable
                                  ) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
        def wrapper(individual: Dict[str, Any]) -> Dict[str, Any]:
            result = base_fn(individual)
            base_fit = result.get('fitness', 0.0) if isinstance(result, dict) else float(result)
            return self.compute_cognitive_fitness(base_fit, individual)
        return wrapper

    def attach(self, matrix: Any) -> None:
        self._matrix = matrix
        signal = self.get_consciousness_signal()
        logger.info("cognitive evaluator attached: energy=%.3f entropy=%.3f attention=%.3f",
                     signal['energy'], signal['entropy'], signal['attention'])

    def detach(self) -> None:
        self._matrix = None
