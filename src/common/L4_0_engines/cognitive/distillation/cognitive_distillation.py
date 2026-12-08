from __future__ import annotations
from common.L3_0_base import BaseModule
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class CognitiveDistillationController(BaseModule):
    def __init__(self, base_temperature: float = 4.0, base_alpha: float = 0.7):
        self.base_temperature = base_temperature
        self.base_alpha = base_alpha
        self.temperature = base_temperature
        self.alpha = base_alpha
        self._last_signal: Dict[str, float] = {}

    def adapt_from_signal(self, energy: float, entropy: float,
                          attention: Optional[float] = None) -> Dict[str, float]:
        clamped_energy = max(0.1, min(1.0, energy))
        clamped_entropy = max(0.0, min(1.0, entropy))
        attn = max(0.1, min(1.0, attention or 0.5))

        self.temperature = self.base_temperature * (2.0 - clamped_energy) * (0.5 + clamped_entropy)
        self.temperature = max(1.0, min(10.0, self.temperature))

        self.alpha = self.base_alpha * (0.5 + clamped_energy * 0.5) * (0.5 + attn * 0.5)
        self.alpha = max(0.3, min(0.95, self.alpha))

        self._last_signal = {'energy': clamped_energy, 'entropy': clamped_entropy,
                            'attention': attn}

        logger.debug("distillation adapted: T=%.2f alpha=%.2f (e=%.2f h=%.2f a=%.2f)",
                      self.temperature, self.alpha, energy, entropy, attn)

        return {'temperature': self.temperature, 'alpha': self.alpha,
                'base_temperature': self.base_temperature, 'base_alpha': self.base_alpha,
                'signal': self._last_signal}

    def adapt_from_cognitive_evaluator(self, evaluator: Any) -> Dict[str, float]:
        signal = evaluator.get_consciousness_signal()
        return self.adapt_from_signal(
            energy=signal.get('energy', 0.7),
            entropy=signal.get('entropy', 0.3),
            attention=signal.get('attention', 0.5),
        )

    def get_params(self) -> Dict[str, float]:
        return {'temperature': self.temperature, 'alpha': self.alpha}

    def explain(self) -> str:
        e = self._last_signal.get('energy', '?')
        h = self._last_signal.get('entropy', '?')
        if isinstance(e, float) and e > 0.7:
            return "high energy → low T (strict imitation), high alpha (trust labels)"
        elif isinstance(h, float) and h > 0.5:
            return "high entropy → high T (creative exploration), low alpha (trust teacher)"
        else:
            return f"T={self.temperature:.1f} alpha={self.alpha:.2f}"
