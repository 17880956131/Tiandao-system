# -*- coding: utf-8 -*-
"""
扩散预测组件
"""

import numpy as np
from typing import Optional, Dict, Any

from common.L4_1_models.world_model.core.base_model import BaseCognitiveComponent


class DiffusionPredictor(BaseCognitiveComponent):
    """扩散预测组件"""
    
    def __init__(self, state_dim: int = 256, steps: int = 10, config: Optional[Dict[str, Any]] = None):
        super().__init__(state_dim)
        self.steps = steps
        self._config = config or {}
        self._beta_start = 1e-4
        self._beta_end = 0.02
        
        self._betas = self._linear_beta_schedule(self.steps)
        self._alphas = 1.0 - self._betas
        self._alphas_cumprod = np.cumprod(self._alphas)
    
    def _linear_beta_schedule(self, timesteps: int) -> np.ndarray:
        """线性beta调度"""
        return np.linspace(self._beta_start, self._beta_end, timesteps)
    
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
        
        if horizon == 1:
            return self._diffusion_step(state)
        
        predictions = []
        current_state = state.copy()
        for _ in range(horizon):
            current_state = self._diffusion_step(current_state)
            predictions.append(current_state)
        
        return np.array(predictions)
    
    def _diffusion_step(self, state: np.ndarray) -> np.ndarray:
        """单步扩散预测"""
        noise = np.random.randn(*state.shape)
        
        for t in range(self.steps):
            sqrt_alpha_t = np.sqrt(self._alphas[t])
            sqrt_one_minus_alpha_t = np.sqrt(1 - self._alphas[t])
            
            state = sqrt_alpha_t * state + sqrt_one_minus_alpha_t * noise
        
        return state
    
    def update(self, state: np.ndarray) -> None:
        """更新认知状态"""
        pass
    
    def _resize_state(self, state: np.ndarray) -> np.ndarray:
        """调整状态维度"""
        if len(state) < self._state_dim:
            return np.pad(state, (0, self._state_dim - len(state)))
        return state[:self._state_dim]