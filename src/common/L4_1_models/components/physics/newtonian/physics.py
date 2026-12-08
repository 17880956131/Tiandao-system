# -*- coding: utf-8 -*-
"""
牛顿物理引擎组件
"""

import numpy as np
from typing import Optional, Dict, Any

from ..base_model import BasePhysicsComponent


class NewtonianPhysics(BasePhysicsComponent):
    """牛顿物理引擎组件"""
    
    def __init__(self, state_dim: int = 256, config: Optional[Dict[str, Any]] = None):
        super().__init__(state_dim)
        self._mass = 1.0
        self._gravity = 9.8
        self._friction = 0.99
        self._config = config or {}
        
        if 'mass' in self._config:
            self._mass = self._config['mass']
        if 'gravity' in self._config:
            self._gravity = self._config['gravity']
        if 'friction' in self._config:
            self._friction = self._config['friction']
    
    def step(self, state: np.ndarray, action: Optional[np.ndarray] = None) -> np.ndarray:
        """执行一步物理模拟
        
        Args:
            state: 当前状态向量，前半部分为位置，后半部分为速度
            action: 作用力
            
        Returns:
            下一状态
        """
        if len(state) != self._state_dim:
            state = self._resize_state(state)
        
        half_dim = self._state_dim // 2
        
        position = state[:half_dim]
        velocity = state[half_dim:]
        
        acceleration = np.zeros(half_dim)
        
        if action is not None:
            action = np.asarray(action, dtype=np.float32).flatten()
            if len(action) < half_dim:
                action = np.pad(action, (0, half_dim - len(action)))
            action = action[:half_dim]
            acceleration += action / self._mass
        
        acceleration[-1] -= self._gravity
        
        new_velocity = velocity + acceleration
        new_velocity *= self._friction
        
        new_position = position + new_velocity
        
        new_state = np.concatenate([new_position, new_velocity])
        
        self._current_state = new_state
        
        return new_state
    
    def _resize_state(self, state: np.ndarray) -> np.ndarray:
        """调整状态维度"""
        if len(state) < self._state_dim:
            return np.pad(state, (0, self._state_dim - len(state)))
        return state[:self._state_dim]