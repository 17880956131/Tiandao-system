# -*- coding: utf-8 -*-
"""
MuJoCo物理引擎组件
"""

import numpy as np
from typing import Optional, Dict, Any

from ..base_model import BasePhysicsComponent
import logging
_logger = logging.getLogger(__name__)


class MujocoPhysics(BasePhysicsComponent):
    """MuJoCo物理引擎适配器组件"""
    
    def __init__(self, state_dim: int = 256, config: Optional[Dict[str, Any]] = None):
        super().__init__(state_dim)
        self._config = config or {}
        self._simulator = None
        self._initialized = False
        
        self._init_mujoco()
    
    def _init_mujoco(self):
        """初始化MuJoCo模拟器"""
        try:
            import mujoco
            self._simulator = mujoco.MjModel.from_xml_path(
                self._config.get('xml_path', 'default.xml')
            )
            self._data = mujoco.MjData(self._simulator)
            self._initialized = True
        except ImportError as e:
            _logger.debug("_init_mujoco 执行失败: %s", e)
            self._initialized = False
    
    def step(self, state: np.ndarray, action: Optional[np.ndarray] = None) -> np.ndarray:
        """执行一步MuJoCo模拟
        
        Args:
            state: 当前状态向量
            action: 控制动作
            
        Returns:
            下一状态
        """
        if not self._initialized:
            return self._fallback_step(state, action)
        
        if len(state) != self._state_dim:
            state = self._resize_state(state)
        
        self._data.qpos[:] = state[:len(self._data.qpos)]
        self._data.qvel[:] = state[len(self._data.qpos):len(self._data.qpos) + len(self._data.qvel)]
        
        if action is not None:
            self._data.ctrl[:] = action[:len(self._data.ctrl)]
        
        mujoco.mj_step(self._simulator, self._data)
        
        new_state = np.zeros(self._state_dim)
        new_state[:len(self._data.qpos)] = self._data.qpos
        new_state[len(self._data.qpos):len(self._data.qpos) + len(self._data.qvel)] = self._data.qvel
        
        self._current_state = new_state
        
        return new_state
    
    def _fallback_step(self, state: np.ndarray, action: Optional[np.ndarray] = None) -> np.ndarray:
        """MuJoCo不可用时的回退步骤"""
        if action is not None:
            return state + 0.1 * action[:len(state)] if len(action) > len(state) else state + 0.1 * action
        return state * 0.99