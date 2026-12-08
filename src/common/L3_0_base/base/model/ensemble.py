# -*- coding: utf-8 -*-
"""
模型集成基类

用于多模型输出集成、参数平均等场景的基类。
与 BaseEnsemble（投票模式）不同，此基类面向模型集成场景。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

from common.L3_0_base.base.module.module import BaseModule
from common.L3_0_base.base.ensemble.ensemble import EnsembleOutput


from common.L3_0_base.base.ensemble.ensemble import EnsembleStrategy


@dataclass
class ModelWeight:
    """模型权重配置"""
    model_name: str
    weight: float = 1.0
    confidence: Optional[float] = None


# EnsembleOutput imported from common.L3_0_base.base.ensemble.ensemble


class BaseModelEnsemble(BaseModule):
    """模型集成基类

    适用于多模型输出集成、参数平均等场景。
    与 BaseEnsemble（投票模式）的区别：
    - BaseEnsemble: 面向投票器/分类器集成
    - BaseModelEnsemble: 面向模型输出集成
    """

    def __init__(self, models: Optional[Dict[str, Any]] = None,
                 weights: Optional[Dict[str, float]] = None):
        super().__init__()
        self._models = models or {}
        self._model_names = list(self._models.keys())
        self._weights = self._normalize_weights(weights) if weights else self._default_weights()

    def _default_weights(self) -> Dict[str, float]:
        """默认权重：平均分配"""
        n = len(self._model_names)
        if n == 0:
            return {}
        return {name: 1.0 / n for name in self._model_names}

    def _normalize_weights(self, weights: Dict[str, float]) -> Dict[str, float]:
        """归一化权重"""
        total = sum(w for name, w in weights.items() if name in self._models)
        if total <= 0:
            return self._default_weights()
        return {name: w / total for name, w in weights.items() if name in self._models}

    def add_model(self, name: str, model: Any, weight: float = 1.0):
        """添加模型"""
        self._models[name] = model
        if name not in self._model_names:
            self._model_names.append(name)
        self._weights[name] = weight
        self._weights = self._normalize_weights(self._weights)

    def remove_model(self, name: str):
        """移除模型"""
        if name in self._models:
            del self._models[name]
            self._model_names.remove(name)
            if name in self._weights:
                del self._weights[name]
            self._weights = self._normalize_weights(self._weights)

    def predict(self, *args, **kwargs) -> EnsembleOutput:
        """集成预测（子类实现）"""
        raise NotImplementedError

    def get_status(self) -> Dict[str, Any]:
        """获取集成状态"""
        return {
            "model_count": len(self._models),
            "model_names": self._model_names,
            "weights": self._weights,
        }

    @property
    def models(self) -> Dict[str, Any]:
        return self._models

    @property
    def model_names(self) -> List[str]:
        return self._model_names

    @property
    def weights(self) -> Dict[str, float]:
        return self._weights


__all__ = [
    "EnsembleStrategy",
    "ModelWeight",
    "EnsembleOutput",
    "BaseModelEnsemble",
]