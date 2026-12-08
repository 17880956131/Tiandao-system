# -*- coding: utf-8 -*-
"""
光流场提取组件
"""

import numpy as np
from typing import Optional, Dict, Any

from ..base_model import BasePerceptionComponent


class OpticalFlowL412(BasePerceptionComponent):
    """光流场提取组件"""
    def __init__(self, method: str = "farneback", config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.method = method
        self._flow_history = []
    
    def process(self, observation: np.ndarray) -> np.ndarray:
        """计算光流场
        
        Args:
            observation: 输入图像 (H, W, 3)
            
        Returns:
            光流场 (H, W, 2)
        """
        if observation.ndim != 3:
            raise ValueError("Observation must be a 3D array (H, W, 3)")
        
        height, width = observation.shape[:2]
        
        if self.method == "farneback":
            flow = self._compute_farneback_flow(observation)
        elif self.method == "simple":
            flow = self._compute_simple_flow(observation)
        else:
            flow = self._compute_simple_flow(observation)
        
        self._flow_history.append(flow)
        if len(self._flow_history) > 10:
            self._flow_history = self._flow_history[-5:]
        
        return flow
    
    def _compute_farneback_flow(self, image: np.ndarray) -> np.ndarray:
        """使用Farneback算法计算光流（简化实现）"""
        height, width = image.shape[:2]
        flow = np.zeros((height, width, 2), dtype=np.float32)
        
        gray = np.mean(image, axis=2) if image.ndim == 3 else image
        
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                dy = gray[y + 1, x] - gray[y - 1, x]
                dx = gray[y, x + 1] - gray[y, x - 1]
                flow[y, x] = [dx, dy]
        
        return flow
    
    def _compute_simple_flow(self, image: np.ndarray) -> np.ndarray:
        """简化光流计算"""
        height, width = image.shape[:2]
        flow = np.zeros((height, width, 2), dtype=np.float32)
        
        if len(self._flow_history) > 0:
            prev_flow = self._flow_history[-1]
            flow = prev_flow * 0.9
        
        return flow
    
    def get_flow_magnitude(self) -> np.ndarray:
        """获取光流幅度"""
        if not self._flow_history:
            return np.zeros((1, 1))
        flow = self._flow_history[-1]
        return np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)


# 兼容别名（修复型就地改）：外部模块以 OpticalFlow 名称引用本组件
OpticalFlow = OpticalFlowL412