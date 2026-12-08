# -*- coding: utf-8 -*-
"""
多模型对齐组件
"""

import numpy as np
from typing import Optional, Dict, Any

from ..base_model import BaseAlignmentComponent
from .alignment.state.alignment_state_aligner import StateAligner
import logging
_logger = logging.getLogger(__name__)


class MultiModelAligner(BaseAlignmentComponent):
    """多模型对齐组件 - 协调多个世界模型的输出"""
    
    def __init__(self, model_names: Optional[list] = None, config: Optional[Dict[str, Any]] = None):
        super().__init__(model_names)
        self._config = config or {}
        self._state_aligner = StateAligner(model_names)
        self._models = {}
        self._weights = {}
    
    def add_model(self, name: str, model) -> None:
        """添加模型"""
        self._models[name] = model
        self._weights[name] = 1.0 / (len(self._models) + 1)
        
        for key in self._weights:
            self._weights[key] = 1.0 / len(self._models)
    
    def remove_model(self, name: str) -> None:
        """移除模型"""
        if name in self._models:
            del self._models[name]
            for key in self._weights:
                self._weights[key] = 1.0 / len(self._models) if self._models else 0.0
    
    def align(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """对齐多个模型的预测
        
        Args:
            predictions: 各模型的预测结果字典
            
        Returns:
            对齐后的统一状态
        """
        return self._state_aligner.align(predictions)
    
    def compute_consistency(self, predictions: Dict[str, np.ndarray]) -> float:
        """计算预测的一致性分数"""
        return self._state_aligner.compute_consistency(predictions)
    
    def predict(self, state: np.ndarray) -> np.ndarray:
        """使用所有已注册模型进行预测并对齐"""
        if not self._models:
            return state
        
        predictions = {}
        for name, model in self._models.items():
            try:
                pred = model.predict(state)
                if hasattr(pred, 'next_state'):
                    predictions[name] = pred.next_state
                else:
                    predictions[name] = pred
            except Exception as e:
                _logger.warning("predict 执行失败: %s", e)
                predictions[name] = state
        
        return self.align(predictions)