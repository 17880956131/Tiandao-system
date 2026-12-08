# -*- coding: utf-8 -*-
"""
状态对齐组件
"""

import numpy as np
from typing import Optional, Dict, Any

from ..base_model import BaseAlignmentComponent


class StateAligner(BaseAlignmentComponent):
    """状态对齐组件"""
    
    def __init__(self, model_names: Optional[list] = None, config: Optional[Dict[str, Any]] = None):
        super().__init__(model_names)
        self._config = config or {}
        self._alignment_matrix = None
    
    def align(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """对齐多个模型的预测
        
        Args:
            predictions: 各模型的预测结果字典
            
        Returns:
            对齐后的统一状态
        """
        if not predictions:
            return np.zeros(256)
        
        values = list(predictions.values())
        shapes = [v.shape for v in values]
        
        target_shape = max(shapes, key=lambda x: x[0] if isinstance(x, tuple) else x)
        if isinstance(target_shape, tuple):
            target_dim = target_shape[0]
        else:
            target_dim = target_shape
        
        normalized = []
        for pred in values:
            if len(pred) < target_dim:
                normalized.append(np.pad(pred, (0, target_dim - len(pred))))
            else:
                normalized.append(pred[:target_dim])
        
        aligned = self._compute_alignment(normalized)
        
        return aligned
    
    def _compute_alignment(self, predictions: list) -> np.ndarray:
        """计算对齐"""
        predictions = np.array(predictions)
        
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0) + 1e-8
        
        aligned = (predictions - mean_pred) / std_pred
        
        weights = 1.0 / (std_pred + 1e-8)
        weights = weights / np.sum(weights)
        
        result = np.sum(aligned * weights, axis=0)
        
        return result
    
    def compute_consistency(self, predictions: Dict[str, np.ndarray]) -> float:
        """计算预测的一致性分数
        
        Args:
            predictions: 各模型的预测结果字典
            
        Returns:
            一致性分数
        """
        if len(predictions) < 2:
            return 1.0
        
        values = list(predictions.values())
        
        if len(set(len(v) for v in values)) > 1:
            max_len = max(len(v) for v in values)
            values = [np.resize(v, max_len) for v in values]
        
        predictions_array = np.array(values)
        
        pairwise_distances = []
        for i in range(len(predictions_array)):
            for j in range(i + 1, len(predictions_array)):
                dist = np.mean((predictions_array[i] - predictions_array[j]) ** 2)
                pairwise_distances.append(dist)
        
        avg_distance = np.mean(pairwise_distances)
        consistency = 1.0 / (1.0 + avg_distance)
        
        return consistency