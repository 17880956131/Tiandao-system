# -*- coding: utf-8 -*-
"""
深度估计组件
"""

import numpy as np
from typing import Optional, Dict, Any

from ..base_model import BasePerceptionComponent


class DepthEstimator(BasePerceptionComponent):
    """深度估计组件"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
    
    def process(self, observation: np.ndarray) -> np.ndarray:
        """估计深度
        
        Args:
            observation: 输入图像 (H, W, 3)
            
        Returns:
            深度图 (H, W)
        """
        if observation.ndim != 3:
            raise ValueError("Observation must be a 3D array (H, W, 3)")
        
        height, width = observation.shape[:2]
        
        depth = self._estimate_depth(observation)
        
        return depth
    
    def _estimate_depth(self, image: np.ndarray) -> np.ndarray:
        """简化深度估计（向量化，接口不变）"""
        gray = np.mean(image, axis=2)
        depth = (1.0 - gray / 255.0).astype(np.float32)
        return depth