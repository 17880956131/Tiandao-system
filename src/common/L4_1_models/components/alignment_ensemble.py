# -*- coding: utf-8 -*-
"""
对齐集成组件
"""

import numpy as np
from typing import Optional, Dict, Any

from common.L4_1_models.world_model.core.base_model import BaseAlignmentComponent
from .alignment.state.alignment_state_aligner import StateAligner
from .alignment.feature.alignment.feature.aligner import FeatureAligner


class AlignmentEnsemble(BaseAlignmentComponent):
    """对齐集成组件 - 融合多种对齐策略"""
    
    def __init__(self, model_names: Optional[list] = None, config: Optional[Dict[str, Any]] = None):
        super().__init__(model_names)
        self._config = config or {}
        
        self._components = {
            'state': StateAligner(model_names),
            'feature': FeatureAligner(model_names)
        }
        
        self._weights = {
            'state': 0.5,
            'feature': 0.5
        }
    
    def align(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """对齐多个模型的预测"""
        results = {}
        for name, component in self._components.items():
            results[name] = component.align(predictions)
        
        target_dim = max(len(r) for r in results.values())
        
        final_result = np.zeros(target_dim)
        for name, result in results.items():
            if len(result) < target_dim:
                result = np.pad(result, (0, target_dim - len(result)))
            else:
                result = result[:target_dim]
            final_result += result * self._weights[name]
        
        return final_result
    
    def compute_consistency(self, predictions: Dict[str, np.ndarray]) -> float:
        """计算预测的一致性分数"""
        scores = []
        for component in self._components.values():
            scores.append(component.compute_consistency(predictions))
        
        return np.mean(scores)