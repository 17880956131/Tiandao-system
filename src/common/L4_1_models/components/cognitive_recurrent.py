# -*- coding: utf-8 -*-
"""
循环记忆组件
"""

import numpy as np
from typing import Optional, Dict, Any

from common.L4_1_models.world_model.core.base_model import BaseCognitiveComponent


class RecurrentMemory(BaseCognitiveComponent):
    """循环记忆组件"""
    
    def __init__(self, state_dim: int = 256, hidden_size: int = 256, config: Optional[Dict[str, Any]] = None):
        super().__init__(state_dim)
        self.hidden_size = hidden_size
        self._config = config or {}
        
        self._hidden_state = np.zeros(hidden_size)
        self._memory_history = []
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化循环权重"""
        self._W_hh = np.random.randn(self.hidden_size, self.hidden_size) * 0.01
        self._W_xh = np.random.randn(self.hidden_size, self._state_dim) * 0.01
        self._b_h = np.zeros(self.hidden_size)
    
    def predict(self, state: np.ndarray, horizon: int = 1) -> np.ndarray:
        """预测未来状态
        
        Args:
            state: 当前状态
            horizon: 预测步数
            
        Returns:
            预测的状态或状态序列
        """
        if len(state) != self._state_dim:
            state = self._resize_state(state)
        
        hidden = self._update_hidden(state)
        
        if horizon == 1:
            return self._hidden_to_state(hidden)
        
        predictions = []
        current_hidden = hidden.copy()
        for _ in range(horizon):
            current_hidden = np.tanh(current_hidden @ self._W_hh + self._b_h)
            predictions.append(self._hidden_to_state(current_hidden))
        
        return np.array(predictions)
    
    def update(self, state: np.ndarray) -> None:
        """更新循环记忆状态"""
        if len(state) != self._state_dim:
            state = self._resize_state(state)
        
        self._hidden_state = self._update_hidden(state)
        self._memory_history.append(self._hidden_state.copy())
        
        if len(self._memory_history) > 100:
            self._memory_history = self._memory_history[-50:]
    
    def _update_hidden(self, state: np.ndarray) -> np.ndarray:
        """更新隐藏状态"""
        pre_activation = (self._hidden_state @ self._W_hh + 
                          state @ self._W_xh.T + 
                          self._b_h)
        return np.tanh(pre_activation)
    
    def _hidden_to_state(self, hidden: np.ndarray) -> np.ndarray:
        """将隐藏状态转换为输出状态"""
        if len(hidden) >= self._state_dim:
            return hidden[:self._state_dim]
        return np.pad(hidden, (0, self._state_dim - len(hidden)))
    
    def _resize_state(self, state: np.ndarray) -> np.ndarray:
        """调整状态维度"""
        if len(state) < self._state_dim:
            return np.pad(state, (0, self._state_dim - len(state)))
        return state[:self._state_dim]