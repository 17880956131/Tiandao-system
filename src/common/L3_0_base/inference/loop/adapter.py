# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Tuple

from common.L3_0_base import BaseModule


class InferenceLoopAdapter(BaseModule):
    def __init__(self):
        super().__init__()
        self._infer_fn: Optional[Callable] = None
        self._model: Any = None
        self._total_requests = 0
        self._total_latency = 0.0
        self._rejected = 0

    def bind(self, model: Any, infer_fn: Callable):
        self._model = model
        self._infer_fn = infer_fn

    def infer(self, input_data: Any) -> Tuple[Any, float]:
        if self._infer_fn is None:
            raise RuntimeError("Inference loop not bound")
        t0 = time.time()
        result = self._infer_fn(input_data)
        lat = (time.time() - t0) * 1000.0
        self._total_requests += 1
        self._total_latency += lat
        return result, lat

    def import_weights(self, weights: Dict[str, Any]):
        if self._model is None:
            return
        try:
            import torch
            state = {k: torch.as_tensor(v) for k, v in weights.items()}
            self._model.load_state_dict(state, strict=False)
        except ImportError:
            self._weights = weights

    def get_throughput(self) -> float:
        if self._total_latency == 0:
            return 0.0
        return self._total_requests / (self._total_latency / 1000.0)

    def get_rejection_rate(self) -> float:
        if self._total_requests == 0:
            return 0.0
        return self._rejected / self._total_requests
