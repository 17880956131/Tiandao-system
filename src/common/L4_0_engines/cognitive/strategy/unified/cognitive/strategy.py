# -*- coding: utf-8 -*-
# NOTE: UnifiedCognitiveMatrix 名字含 "CognitiveMatrix" 但实际是认知策略调度器
# （CognitiveStrategyRegistry 的封装），不持有矩阵张量，与 CognitiveMatrixCore 不重叠。
# 已审视：保留此实现，但建议未来重命名为 UnifiedCognitiveStrategyDispatcher 以消除命名歧义。
# 整治计划：见 configs/model/wiring/concepts/optimization_cognitive_matrix.yaml
from __future__ import annotations

import time
import logging
from typing import Any, Dict, List, Optional

import numpy as np

from common.L3_0_base import BaseModule

from common.L4_0_engines.cognitive.mode.types import CognitiveMode
from common.L4_0_engines.cognitive.context.cognitive_context import CognitiveContext
from common.L4_0_engines.cognitive.strategy.cognitive.strategy.base import (
    BaseCognitiveStrategy,
    DefaultCognitiveStrategy,
    _DEFAULT_REGISTRY,
)
from common.L4_0_engines.cognitive.strategy.cognitive.strategy.registry import (
    CognitiveStrategyRegistry,
)

logger = logging.getLogger(__name__)


class UnifiedCognitiveMatrix(BaseModule):
    def __init__(self, name: str = "UnifiedCognitiveMatrix",
                 config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._registry = CognitiveStrategyRegistry(
            name="cognitive_strategy_registry",
            config=(config or {}).get("registry_config", {}),
        )
        self._init_defaults()
        self._current_mode: Optional[CognitiveMode] = None
        self._mode_stats: Dict[str, Dict[str, int]] = {}

    def _init_defaults(self):
        for mode in _DEFAULT_REGISTRY:
            strategy = DefaultCognitiveStrategy(mode=mode)
            self._registry.register(mode, strategy)

    def forward(self, state: Dict[str, Any],
                mode: Optional[str] = None) -> Dict[str, Any]:
        context = self._build_context(state)
        self._prepare_strategies()

        if mode is not None:
            cmode = CognitiveMode.from_name(mode)
            strategy = self._registry.get_strategy(cmode)
            if strategy is None:
                logger.warning("模式 %s 未注册，回退自动选择", mode)
                strategy = self._registry.auto_select(context)
        else:
            strategy = self._registry.auto_select(context)

        self._current_mode = strategy.get_mode()
        result = strategy.process(context)
        self._record_mode_usage(self._current_mode.name)
        result["selected_mode"] = self._current_mode.name
        result["timestamp"] = time.time()
        return result

    def get_all_modes(self) -> List[str]:
        return [m.name for m in self._registry.modes]

    def add_mode(self, mode_name: str,
                 strategy: BaseCognitiveStrategy) -> UnifiedCognitiveMatrix:
        mode = CognitiveMode.from_name(mode_name)
        self._registry.register(mode, strategy)
        logger.info("已添加模式: %s", mode.name)
        return self

    def get_mode_stats(self) -> Dict[str, Any]:
        return {
            "current_mode": (
                self._current_mode.name if self._current_mode else None),
            "usage": self._mode_stats,
            "available_modes": self.get_all_modes(),
        }

    def process(self, state: Dict[str, Any],
                mode: Optional[str] = None) -> Dict[str, Any]:
        return self.forward(state, mode=mode)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "matrix_name": self.name,
            "current_mode": (
                self._current_mode.name if self._current_mode else None),
            "mode_usage": self._mode_stats,
            "registry_stats": self._registry.get_stats(),
        }

    def _build_context(self, state: Dict[str, Any]) -> CognitiveContext:
        ctx = CognitiveContext()
        if "state_vector" in state:
            sv = state["state_vector"]
            if isinstance(sv, np.ndarray):
                ctx.state_vector = sv.astype(np.float32)
            else:
                ctx.state_vector = np.array(sv, dtype=np.float32)
        if "memory_state" in state:
            ctx.memory_state = state["memory_state"]
        if "attention_weights" in state:
            aw = state["attention_weights"]
            if isinstance(aw, np.ndarray):
                ctx.attention_weights = aw.astype(np.float32).flatten()[:16]
            else:
                ctx.attention_weights = (
                    np.array(aw, dtype=np.float32).flatten()[:16])
        if "energy_level" in state:
            ctx.energy_level = float(state["energy_level"])
        if "entropy" in state:
            ctx.entropy = float(state["entropy"])
        if "coherence" in state:
            ctx.coherence = float(state["coherence"])
        if "perception_inputs" in state:
            ctx.perception_inputs = state["perception_inputs"]
        if "meta_flags" in state:
            ctx.meta_flags = state["meta_flags"]
        if "focus_depth" in state:
            ctx.focus_depth = int(state["focus_depth"])
        return ctx

    def _prepare_strategies(self):
        for mode, strategy in self._registry._strategies.items():
            if not strategy.is_initialized():
                strategy.initialize()

    def _record_mode_usage(self, mode_name: str):
        if mode_name not in self._mode_stats:
            self._mode_stats[mode_name] = {"calls": 0, "errors": 0}
        self._mode_stats[mode_name]["calls"] += 1
