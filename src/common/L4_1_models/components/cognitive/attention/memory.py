# -*- coding: utf-8 -*-
"""
注意力记忆组件
"""

import numpy as np
from typing import Optional, Dict, Any

from ..base_model import BaseCognitiveComponent


class AttentionMemory(BaseCognitiveComponent):
    """注意力记忆组件"""
    
    def __init__(self, state_dim: int = 256, memory_size: int = 100, config: Optional[Dict[str, Any]] = None):
        super().__init__(state_dim)
        self.memory_size = memory_size
        self._config = config or {}
        
        self._memory = []
        self._attention_weights = []
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化注意力权重"""
        self._W_q = np.random.randn(self._state_dim, self._state_dim) * 0.01
        self._W_k = np.random.randn(self._state_dim, self._state_dim) * 0.01
        self._W_v = np.random.randn(self._state_dim, self._state_dim) * 0.01
    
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
        
        if not self._memory:
            return state
        
        attended_state = self._attention(state)
        
        if horizon == 1:
            return attended_state
        
        predictions = []
        current_state = attended_state.copy()
        for _ in range(horizon):
            current_state = self._attention(current_state)
            predictions.append(current_state)
        
        return np.array(predictions)
    
    def update(self, state: np.ndarray) -> None:
        """更新记忆"""
        if len(state) != self._state_dim:
            state = self._resize_state(state)
        
        self._memory.append(state.copy())
        
        if len(self._memory) > self.memory_size:
            self._memory = self._memory[-self.memory_size:]
    
    def _attention(self, query: np.ndarray) -> np.ndarray:
        """计算注意力加权输出"""
        if not self._memory:
            return query
        
        keys = np.array(self._memory)
        values = np.array(self._memory)
        
        query_proj = query @ self._W_q
        keys_proj = keys @ self._W_k
        
        scores = query_proj @ keys_proj.T
        weights = self._softmax(scores)
        
        self._attention_weights.append(weights)
        
        output = weights @ values @ self._W_v
        
        return output
    
    def _softmax(self, scores: np.ndarray) -> np.ndarray:
        """Softmax函数"""
        exp_scores = np.exp(scores - np.max(scores))
        return exp_scores / np.sum(exp_scores)
    
    def _resize_state(self, state: np.ndarray) -> np.ndarray:
        """调整状态维度"""
        if len(state) < self._state_dim:
            return np.pad(state, (0, self._state_dim - len(state)))
        return state[:self._state_dim]
# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
class CognitiveAttentionMemory: pass
