# -*- coding: utf-8 -*-
"""
特征对齐组件
"""

import numpy as np
from typing import Optional, Dict, Any

from ..base_model import BaseAlignmentComponent


class FeatureAligner(BaseAlignmentComponent):
    """特征对齐组件 - 使用特征空间对齐"""
    
    def __init__(self, model_names: Optional[list] = None, config: Optional[Dict[str, Any]] = None):
        super().__init__(model_names)
        self._config = config or {}
        self._projection_matrix = None
        self._reference_features = None
    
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
        target_dim = max(len(v) for v in values)
        
        normalized = []
        for pred in values:
            if len(pred) < target_dim:
                normalized.append(np.pad(pred, (0, target_dim - len(pred))))
            else:
                normalized.append(pred[:target_dim])
        
        if self._reference_features is None:
            self._reference_features = np.mean(normalized, axis=0)
        
        aligned = self._feature_alignment(normalized)
        
        return aligned
    
    def _feature_alignment(self, predictions: list) -> np.ndarray:
        """执行特征对齐"""
        predictions = np.array(predictions)
        
        if self._projection_matrix is None:
            cov_matrix = np.cov(predictions.T)
            eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
            sorted_indices = np.argsort(eigenvalues)[::-1]
            self._projection_matrix = eigenvectors[:, sorted_indices]
        
        projected = predictions @ self._projection_matrix
        
        weights = np.ones(len(predictions)) / len(predictions)
        
        result = np.sum(projected * weights[:, np.newaxis], axis=0)
        
        return result
    
    def compute_consistency(self, predictions: Dict[str, np.ndarray]) -> float:
        """计算预测的一致性分数"""
        if len(predictions) < 2:
            return 1.0
        
        values = list(predictions.values())
        max_len = max(len(v) for v in values)
        values = [np.resize(v, max_len) for v in values]
        
        predictions_array = np.array(values)
        
        centered = predictions_array - np.mean(predictions_array, axis=0)
        cov_matrix = np.cov(centered.T)
        
        eigenvalues = np.linalg.eigvalsh(cov_matrix)
        explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
        
        consistency = np.sum(explained_variance_ratio[:3])
        
        return consistency