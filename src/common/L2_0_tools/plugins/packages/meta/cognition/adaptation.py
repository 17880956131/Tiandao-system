# -*- coding: utf-8 -*-
"""
适应机制模块
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import time
import logging
from typing import Dict, List, Optional
from .types import AdaptationStrategy, AdaptationRecord


class AdaptationMechanismAdaptationL2(ToolBase):
    """适应机制"""

    def __init__(self):
        self.logger = logging.getLogger('AdaptationMechanism')
        self.adaptation_history: List[AdaptationRecord] = []
        self.current_strategy = AdaptationStrategy.ADAPTIVE
        self.strategy_effectiveness: Dict[AdaptationStrategy, List[float]] = {
            strategy: [] for strategy in AdaptationStrategy
        }

    def adapt(
        self, trigger: str, strategy: Optional[AdaptationStrategy] = None
    ) -> bool:
        """执行适应"""
        if strategy is None:
            strategy = self._select_best_strategy()

        record = AdaptationRecord(
            timestamp=time.time(),
            strategy=strategy,
            trigger=trigger,
            outcome="success",
            effectiveness=0.5
        )
        self.adaptation_history.append(record)
        self.current_strategy = strategy
        return True

    def _select_best_strategy(self) -> AdaptationStrategy:
        """选择最佳策略"""
        best_strategy = AdaptationStrategy.ADAPTIVE
        best_effectiveness = 0.0

        for strategy, effectiveness_list in self.strategy_effectiveness.items():
            if effectiveness_list:
                avg = sum(effectiveness_list) / len(effectiveness_list)
                if avg > best_effectiveness:
                    best_effectiveness = avg
                    best_strategy = strategy

        return best_strategy

    def record_outcome(self, strategy: AdaptationStrategy, effectiveness: float):
        """记录结果"""
        if strategy in self.strategy_effectiveness:
            self.strategy_effectiveness[strategy].append(effectiveness)
            if len(self.strategy_effectiveness[strategy]) > 100:
                self.strategy_effectiveness[strategy].pop(0)

    def get_adaptation_history(
        self, limit: int = 10
    ) -> List[AdaptationRecord]:
        """获取适应历史"""
        return self.adaptation_history[-limit:]

    def get_current_strategy(self) -> AdaptationStrategy:
        """获取当前策略"""
        return self.current_strategy
