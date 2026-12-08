# -*- coding: utf-8 -*-
from __future__ import annotations

import time
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

from common.L3_0_base import BaseModule

try:
    from common.L4_0_engines.cognitive.mode.types import CognitiveMode
except ImportError:
    CognitiveMode = object

try:
    from common.L4_0_engines.cognitive.context.cognitive_context import CognitiveContext
except ImportError:
    CognitiveContext = object

logger = logging.getLogger(__name__)


class BaseCognitiveStrategy(BaseModule, ABC):
    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._call_count = 0
        self._total_time_ms = 0.0
        self._last_output: Optional[Dict[str, Any]] = None

    @abstractmethod
    def process(self, context: CognitiveContext) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def get_mode(self) -> CognitiveMode:
        raise NotImplementedError

    def get_stats(self) -> Dict[str, Any]:
        avg_time = self._total_time_ms / max(self._call_count, 1)
        return {
            "mode": self.get_mode().name,
            "call_count": self._call_count,
            "avg_time_ms": round(avg_time, 3),
            "total_time_ms": round(self._total_time_ms, 3),
            "module_stats": self._stats,
        }

    def _track(self, fn, *args, **kwargs):
        start = time.perf_counter()
        self._call_count += 1
        result = fn(*args, **kwargs)
        self._total_time_ms += (time.perf_counter() - start) * 1000
        self._last_output = result
        return result


class DefaultCognitiveStrategy(BaseCognitiveStrategy):
    def __init__(self, mode: CognitiveMode, name: str = None,
                 config: Dict[str, Any] = None):
        super().__init__(name=name or f"strategy_{mode.name}", config=config)
        self._mode = mode

    def get_mode(self) -> CognitiveMode:
        return self._mode

    def process(self, context: CognitiveContext) -> Dict[str, Any]:
        return self._track(self._dispatch, context)

    def _dispatch(self, ctx: CognitiveContext) -> Dict[str, Any]:
        sv = ctx.state_vector
        handlers = {
            CognitiveMode.MINIMAL: lambda: {
                "output": sv[:32],
                "confidence": float(ctx.energy_level),
            },
            CognitiveMode.PREDICTION: lambda: (lambda d=(
                sv[:32] * ctx.attention_weights[:8].reshape(-1, 1) * 0.1
            ): {
                "output": sv[:32] + d,
                "prediction_delta": d,
                "confidence": float(1.0 - ctx.entropy),
            })(),
            CognitiveMode.MULTIMODAL: lambda: (lambda f=sv[:32].copy(): {
                "output": (f.__setitem__(slice(None), np.clip(
                    f + sum(
                        d.flatten()[:32].astype(np.float32) * 0.1
                        for d in ctx.perception_inputs.values()
                    ) if ctx.perception_inputs else f,
                    -10.0, 10.0)), f)[1],
                "modalities_used": list(ctx.perception_inputs.keys()),
                "confidence": float(ctx.coherence),
            })(),
            CognitiveMode.IIT: lambda: (lambda phi=float(
                np.sum(np.abs(sv[:16])) / max(np.linalg.norm(sv[:16]), 1e-8)
            ): {
                "output": sv[:32] * (0.5 + phi * 0.5),
                "phi_coefficient": round(phi, 4),
                "confidence": float(ctx.coherence),
            })(),
            CognitiveMode.FEDERATED: lambda: {
                "output": np.clip(
                    sv[:32] + np.random.randn(32).astype(np.float32) * 0.01,
                    -10.0, 10.0),
                "privacy_noise_std": 0.01,
                "confidence": float(ctx.energy_level * 0.9),
            },
        }
        handler = handlers.get(self._mode, handlers[CognitiveMode.MINIMAL])
        result = handler()
        result["mode"] = self._mode.name
        return result


_DEFAULT_REGISTRY = {
    CognitiveMode.MINIMAL,
    CognitiveMode.PREDICTION,
    CognitiveMode.MULTIMODAL,
    CognitiveMode.IIT,
    CognitiveMode.FEDERATED,
}
