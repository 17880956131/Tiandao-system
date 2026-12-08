# -*- coding: utf-8 -*-
"""
基础集成类 - 集成投票的基类

提供统一的集成投票接口，支持多种投票策略。
"""

from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum

from ..module.module import BaseModule


class EnsembleStrategy(Enum):
    """集成策略枚举"""
    MAJORITY_VOTE = "majority_vote"
    WEIGHTED_VOTE = "weighted_vote"
    AVERAGE = "average"
    WEIGHTED_AVERAGE = "weighted_average"
    MAX_CONFIDENCE = "max_confidence"
    STACKING = "stacking"
    ENERGY_WEIGHTED = 'ENERGY_WEIGHTED'
    MEAN = 'MEAN'
    VOTING = 'VOTING'
    WEIGHTED_MEAN = 'WEIGHTED_MEAN'


@dataclass
class EnsembleOutput:
    """集成输出"""
    prediction: Any = None
    confidence: float = 0.0
    strategy: str = ""
    votes: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    energies: Optional[List[float]] = None
    individual_predictions: Optional[List[Any]] = None
    weights_used: Optional[List[float]] = None


class L3BaseEnsemble(BaseModule):
    """集成模块基类

    提供统一的集成投票接口，支持注册多个子模型，
    通过不同策略进行集成。

    用法:
        class MyEnsemble(BaseEnsemble):
            def __init__(self):
                super().__init__()
                self.strategy = EnsembleStrategy.WEIGHTED_VOTE

            def _ensemble(self, predictions: List[Any]) -> EnsembleOutput:
                # 具体集成逻辑
                ...
    """

    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._models: Dict[str, Any] = {}
        self._weights: Dict[str, float] = {}
        self._strategy = EnsembleStrategy.MAJORITY_VOTE

    @property
    def strategy(self) -> EnsembleStrategy:
        return self._strategy

    @strategy.setter
    def strategy(self, value: EnsembleStrategy):
        self._strategy = value

    def add_model(self, name: str, model: Any, weight: float = 1.0):
        """添加子模型"""
        self._models[name] = model
        self._weights[name] = weight

    def remove_model(self, name: str):
        """移除子模型"""
        self._models.pop(name, None)
        self._weights.pop(name, None)

    def get_model(self, name: str) -> Optional[Any]:
        return self._models.get(name)

    def list_models(self) -> List[str]:
        return list(self._models.keys())

    def ensemble(self, predictions: List[Any] = None,
                 inputs: Any = None) -> EnsembleOutput:
        """执行集成

        Args:
            predictions: 预计算的预测结果列表
            inputs: 原始输入（如果提供，会先用各模型预测）

        Returns:
            EnsembleOutput 集成结果
        """
        if not self._initialized:
            self.initialize()

        if predictions is None and inputs is not None:
            predictions = []
            for name, model in self._models.items():
                try:
                    pred = model(inputs)
                    predictions.append(pred)
                except Exception as e:
                    self.logger.warning("模型 %s 预测失败: %s", name, e)

        if not predictions:
            return EnsembleOutput(strategy=self._strategy.value)

        return self._ensemble(predictions)

    def _ensemble(self, predictions: List[Any]) -> EnsembleOutput:
        """子类重写此方法实现具体的集成逻辑"""
        raise NotImplementedError("子类必须实现 _ensemble 方法")

    def set_weights(self, weights: Dict[str, float]):
        """设置模型权重"""
        self._weights.update(weights)

    def get_weights(self) -> Dict[str, float]:
        return dict(self._weights)


# P1 fix: Backward-compatible alias
BaseEnsemble = L3BaseEnsemble
