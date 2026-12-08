# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

from common.L3_0_base import BaseModule


class TrainLoopAdapter(BaseModule):
    def __init__(self):
        super().__init__()
        self._train_fn: Optional[Callable] = None
        self._model: Any = None
        self._weights_cache: Dict[str, Any] = {}
        self._step_count = 0
        self._last_loss = 0.0

    def bind(self, model: Any, train_fn: Callable):
        self._model = model
        self._train_fn = train_fn

    def train_step(self, batch: Any) -> Tuple[float, Dict[str, Any]]:
        if self._train_fn is None:
            raise RuntimeError("Train loop not bound")
        loss, metrics = self._train_fn(batch)
        self._step_count += 1
        self._last_loss = float(loss) if hasattr(loss, '__float__') else float(loss)
        return self._last_loss, metrics

    def export_weights(self) -> Dict[str, Any]:
        if self._model is None:
            return {}
        try:
            state = self._model.state_dict()
            return {k: v.detach().cpu().numpy() for k, v in state.items()}
        except Exception:
            return dict(self._weights_cache)

    def get_step_count(self) -> int:
        return self._step_count

    def get_last_loss(self) -> float:
        return self._last_loss
