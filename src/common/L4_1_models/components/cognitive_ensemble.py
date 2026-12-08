# -*- coding: utf-8 -*-
"""
认知集成组件
"""

import numpy as np
from typing import Optional, Dict, Any

from common.L4_1_models.world_model.core.base_model import BaseCognitiveComponent
from .cognitive_diffusion import DiffusionPredictor
from .cognitive_recurrent import RecurrentMemory
from .cognitive.attention.cognitive_attention_memory import AttentionMemory


class CognitiveEnsemble(BaseCognitiveComponent):
    """认知集成组件 - 融合多种认知机制"""
    
    def __init__(self, state_dim: int = 256, config: Optional[Dict[str, Any]] = None):
        super().__init__(state_dim)
        self._config = config or {}
        
        self._components = {
            'diffusion': DiffusionPredictor(state_dim),
            'recurrent': RecurrentMemory(state_dim),
            'attention': AttentionMemory(state_dim)
        }
        
        self._weights = {
            'diffusion': 0.33,
            'recurrent': 0.33,
            'attention': 0.34
        }
    
    def predict(self, state: np.ndarray, horizon: int = 1) -> np.ndarray:
        """集成预测
        
        Args:
            state: 当前状态
            horizon: 预测步数
            
        Returns:
            集成预测的状态或状态序列
        """
        if len(state) != self._state_dim:
            state = self._resize_state(state)
        
        predictions = {}
        for name, component in self._components.items():
            predictions[name] = component.predict(state, horizon)
        
        return self._ensemble(predictions, horizon)
    
    def update(self, state: np.ndarray) -> None:
        """更新所有组件"""
        if len(state) != self._state_dim:
            state = self._resize_state(state)
        
        for component in self._components.values():
            component.update(state)
    
    def _ensemble(self, predictions: Dict[str, np.ndarray], horizon: int) -> np.ndarray:
        """集成多个组件的预测"""
        if horizon == 1:
            result = np.zeros(self._state_dim)
            for name, pred in predictions.items():
                result += pred * self._weights[name]
            return result
        
        results = []
        for step in range(horizon):
            step_result = np.zeros(self._state_dim)
            for name, pred in predictions.items():
                step_result += pred[step] * self._weights[name]
            results.append(step_result)
        
        return np.array(results)
    
    def _resize_state(self, state: np.ndarray) -> np.ndarray:
        """调整状态维度"""
        if len(state) < self._state_dim:
            return np.pad(state, (0, self._state_dim - len(state)))
        return state[:self._state_dim]