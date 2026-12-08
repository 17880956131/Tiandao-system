# -*- coding: utf-8 -*-
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base import BaseModule
from common.L4_0_engines.cognitive.mode.types import CognitiveMode
from common.L4_0_engines.cognitive.context.cognitive_context import CognitiveContext
from common.L4_0_engines.cognitive.strategy.cognitive.strategy.base import (
    BaseCognitiveStrategy,
    DefaultCognitiveStrategy,
    _DEFAULT_REGISTRY,
)

logger = logging.getLogger(__name__)


class CognitiveStrategyRegistry(BaseModule):
    def __init__(self, name: str = "CognitiveStrategyRegistry",
                 config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._strategies: Dict[CognitiveMode, BaseCognitiveStrategy] = {}
        self._selector_history: List[Tuple[CognitiveMode, float]] = []
        self._auto_select_count = 0

    def register(self, mode: CognitiveMode,
                 strategy: BaseCognitiveStrategy) -> CognitiveStrategyRegistry:
        if not isinstance(mode, CognitiveMode):
            mode = CognitiveMode.from_name(str(mode))
        self._strategies[mode] = strategy
        strategy.initialize()
        logger.info("策略已注册: %s -> %s", mode.name, strategy.name)
        return self

    def get_strategy(self, mode: CognitiveMode) -> Optional[BaseCognitiveStrategy]:
        if not isinstance(mode, CognitiveMode):
            mode = CognitiveMode.from_name(str(mode))
        return self._strategies.get(mode)

    def load_from_config(self,
                         config_dict: Dict[str, Any]) -> CognitiveStrategyRegistry:
        modes_config = config_dict.get("modes", {})
        for mode_name, mode_cfg in modes_config.items():
            try:
                mode = CognitiveMode.from_name(mode_name)
            except Exception as e:
                logger.warning("load_from_config 执行失败: %s", e)
                logger.warning("跳过未知模式: %s", mode_name)
                continue
            strategy_cls_name = mode_cfg.get("strategy_class", "")
            strategy_config = mode_cfg.get("config", {})
            strategy = None
            if strategy_cls_name:
                try:
                    mod_path, cls_name = strategy_cls_name.rsplit(".", 1)
                    mod = __import__(mod_path, fromlist=[cls_name])
                    cls = getattr(mod, cls_name)
                    strategy = cls(
                        name=f"strategy_{mode.name}", config=strategy_config)
                except Exception as e:
                    logger.warning("无法加载策略类 %s: %s", strategy_cls_name, e)
                    continue
            elif mode in _DEFAULT_REGISTRY:
                strategy = DefaultCognitiveStrategy(
                    mode=mode, name=f"strategy_{mode.name}",
                    config=strategy_config)
            if strategy is None:
                logger.warning("模式 %s 无可用策略，跳过", mode.name)
                continue
            self.register(mode, strategy)
        return self

    def auto_select(self, context: CognitiveContext) -> BaseCognitiveStrategy:
        self._auto_select_count += 1
        if not self._strategies:
            fallback = DefaultCognitiveStrategy(mode=CognitiveMode.MINIMAL)
            self._strategies[CognitiveMode.MINIMAL] = fallback
            fallback.initialize()
            self._selector_history.append((CognitiveMode.MINIMAL, 0.0))
            return fallback
        scores: List[Tuple[CognitiveMode, float]] = []
        complexity = context.get_complexity()
        urgency = context.get_urgency()
        for mode, _ in self._strategies.items():
            score = self._compute_mode_fitness(
                mode, context, complexity, urgency)
            scores.append((mode, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        best_mode, best_score = scores[0]
        self._selector_history.append((best_mode, best_score))
        strategy = self._strategies[best_mode]
        logger.debug(
            "自动选择: %s (score=%.3f, complexity=%.3f, urgency=%.3f)",
            best_mode.name, best_score, complexity, urgency)
        return strategy

    def _compute_mode_fitness(self, mode: CognitiveMode, ctx: CognitiveContext,
                              complexity: float, urgency: float) -> float:
        n_mods = len(ctx.perception_inputs)
        dispatch = {
            CognitiveMode.MINIMAL:
                1.0 - complexity * 0.8 - urgency * 0.2,
            CognitiveMode.PREDICTION:
                complexity * 0.7 + (1.0 - urgency) * 0.3,
            CognitiveMode.MULTIMODAL:
                min(1.0, n_mods * 0.3 + complexity * 0.4 + ctx.coherence * 0.3),
            CognitiveMode.IIT:
                ctx.coherence * 0.5 + complexity * 0.3 + ctx.energy_level * 0.2,
            CognitiveMode.FEDERATED:
                ctx.meta_flags.get("distributed", False) * 0.8 + urgency * 0.2,
            CognitiveMode.QUANTUM:
                ctx.meta_flags.get("quantum_available", False) * 0.8
                + complexity * 0.2,
            CognitiveMode.SUBSYSTEM:
                min(1.0, n_mods * 0.25 + complexity * 0.5 + urgency * 0.25),
        }
        return dispatch.get(mode, 0.5)

    @property
    def modes(self) -> List[CognitiveMode]:
        return list(self._strategies.keys())

    def get_stats(self) -> Dict[str, Any]:
        strategy_stats = {}
        for mode, s in self._strategies.items():
            strategy_stats[mode.name] = s.get_stats()
        return {
            "registered_modes": [m.name for m in self._strategies],
            "auto_select_count": self._auto_select_count,
            "recent_selections": [
                (m.name, round(s, 3))
                for m, s in self._selector_history[-5:]
            ],
            "strategies": strategy_stats,
        }
