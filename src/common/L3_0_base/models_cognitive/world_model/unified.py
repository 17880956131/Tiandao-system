# -*- coding: utf-8 -*-
"""统一世界模型 - Unified World Model

提供世界状态管理和预测能力
基于Git历史恢复的完整实现
"""

import warnings
warnings.warn(
    "unified_world_model is deprecated, use BaseWorldModel from "
    "common.L3_0_base.base.world.model",
    DeprecationWarning,
    stacklevel=2,
)

from typing import Any
import numpy as np

from common.L3_0_base import BaseModule

try:
    from common.L4_1_models.cognitive.unified.world.model_pkg import (
        WorldModelState, StateType, WorldState, UnifiedWorldModel
    )
except ImportError:
    WorldModelState = None
    StateType = None
    WorldState = None
    UnifiedWorldModel = None

try:
    from common.L4_1_models.cognitive.unified.world.model_pkg.world_core import WorldModelMixin
except ImportError:
    WorldModelMixin = object


class UnifiedWorldModelEnhanced(WorldModelMixin, BaseModule):
    """增强版统一世界模型

    继承自WorldModelMixin，包含完整的状态管理和预测功能
    """

    def __init__(self, state_dim=256, action_dim=64, hidden_dim=512):
        """初始化增强版世界模型

        注意：UnifiedWorldModelEnhanced 已废弃，仅为兼容保留。
        后续统一归并到 WorldModelCore（见 docs/design/世界模型本质化命名清单.md）。

        Args:
            state_dim: 状态向量维度
            action_dim: 动作向量维度
            hidden_dim: 隐藏层维度
        """
        warnings.warn(
            "UnifiedWorldModelEnhanced is deprecated and will be removed after 2 "
            "release cycles; use BaseWorldModel (or the unified WorldModelCore) "
            "instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.init_world(state_dim, action_dim, hidden_dim)
        BaseModule.__init__(self, name='UnifiedWorldModelEnhanced')
    
    def simulate(self, initial_state: Any, actions: list, steps: int = 10) -> list:
        """模拟一系列动作后的状态
        
        Args:
            initial_state: 初始状态
            actions: 动作序列
            steps: 预测步数
            
        Returns:
            预测状态序列
        """
        if not self._initialized:
            return []
        
        predictions = []
        
        for action in actions[:steps]:
            next_state = self.act(action if isinstance(action, (list, tuple)) else [action])
            predictions.append(next_state)
        
        return predictions
    
    def get_prediction_horizon(self) -> int:
        """获取预测时间范围
        
        Returns:
            最大预测步数
        """
        return 1000
    
    def reset(self):
        """重置世界模型状态"""
        self.current_state = np.zeros(self.state_dim)
        self.state_history = []
        self.world_state = "RUNNING"
    
    def shutdown(self) -> bool:
        """关闭世界模型"""
        return super().shutdown()


__all__ = [
    "WorldModelState", 
    "StateType", 
    "WorldState", 
    "UnifiedWorldModel",
    "UnifiedWorldModelEnhanced"
]
