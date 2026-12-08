# -*- coding: utf-8 -*-
"""
PDE物理引擎组件
"""

import numpy as np
from typing import Optional, Dict, Any, List

from ..base_model import BasePhysicsComponent


class PDEPhysics(BasePhysicsComponent):
    """PDE物理引擎组件 - 支持热传导、波传播、流体模拟"""
    
    def __init__(self, grid_size: int = 32, equations: Optional[List[str]] = None, config: Optional[Dict[str, Any]] = None):
        if isinstance(grid_size, tuple):
            self._grid_height, self._grid_width = grid_size
            state_dim = grid_size[0] * grid_size[1]
        else:
            self._grid_height = grid_size
            self._grid_width = grid_size
            state_dim = grid_size * grid_size
        super().__init__(state_dim)
        self.grid_size = grid_size
        self.equations = equations or ["heat"]
        self._dt = 0.01
        self._alpha = 0.1
        self._config = config or {}
        
        if 'dt' in self._config:
            self._dt = self._config['dt']
        if 'alpha' in self._config:
            self._alpha = self._config['alpha']
    
    def step(self, state: np.ndarray, action: Optional[np.ndarray] = None) -> np.ndarray:
        """执行一步PDE模拟
        
        Args:
            state: 当前状态（展平的网格）
            action: 可选的外部输入
            
        Returns:
            下一状态
        """
        grid = self._reshape_to_grid(state)
        
        for equation in self.equations:
            if equation == "heat":
                grid = self._apply_heat_equation(grid)
            elif equation == "wave":
                grid = self._apply_wave_equation(grid)
            elif equation == "fluid":
                grid = self._apply_fluid_equation(grid)
        
        if action is not None:
            action_grid = self._reshape_to_grid(action)
            grid += action_grid * 0.1
        
        new_state = grid.flatten()
        self._current_state = new_state
        
        return new_state
    
    def _reshape_to_grid(self, state: np.ndarray) -> np.ndarray:
        """将状态向量转换为网格"""
        target_size = self._grid_height * self._grid_width
        if len(state) != target_size:
            state = np.resize(state, target_size)
        return state.reshape((self._grid_height, self._grid_width))
    
    def _apply_heat_equation(self, grid: np.ndarray) -> np.ndarray:
        """应用热传导方程"""
        new_grid = grid.copy()
        
        for i in range(1, self._grid_height - 1):
            for j in range(1, self._grid_width - 1):
                laplacian = (
                    grid[i + 1, j] + grid[i - 1, j] +
                    grid[i, j + 1] + grid[i, j - 1] -
                    4 * grid[i, j]
                )
                new_grid[i, j] += self._alpha * self._dt * laplacian
        
        return new_grid
    
    def _apply_wave_equation(self, grid: np.ndarray) -> np.ndarray:
        """应用波动方程"""
        new_grid = grid.copy()
        
        for i in range(1, self._grid_height - 1):
            for j in range(1, self._grid_width - 1):
                laplacian = (
                    grid[i + 1, j] + grid[i - 1, j] +
                    grid[i, j + 1] + grid[i, j - 1] -
                    4 * grid[i, j]
                )
                new_grid[i, j] += self._alpha * self._dt * laplacian
        
        return new_grid
    
    def _apply_fluid_equation(self, grid: np.ndarray) -> np.ndarray:
        """应用简化流体方程"""
        new_grid = grid.copy()
        
        for i in range(1, self._grid_height - 1):
            for j in range(1, self._grid_width - 1):
                new_grid[i, j] = (
                    0.25 * (grid[i + 1, j] + grid[i - 1, j] +
                            grid[i, j + 1] + grid[i, j - 1])
                )
        
        return new_grid