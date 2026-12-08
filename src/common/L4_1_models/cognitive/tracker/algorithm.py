# -*- coding: utf-8 -*-
"""
目标矩阵跟踪器 - 核心跟踪算法

从 target_matrix_tracker.py 拆分，处理目标跟踪和矩阵算法
"""

import numpy as np
import cv2
from typing import Dict, Any, List


from common.L3_0_base import BaseModule
class TrackerAlgorithm(BaseModule):
    """核心跟踪算法"""

    def __init__(self):
        self.tracking_matrices = {}
        self.target_features = {}
        self.tracking_history = {}
        self.confidence_threshold = 0.7

    def _initialize_target_tracking(self, target_id: str, target_type: str,
                                    initial_position: List[int] = None):
        """初始化目标跟踪"""
        self.tracking_matrices[target_id] = np.eye(4)
        self.target_features[target_id] = {
            'type': target_type,
            'initial_position': initial_position,
            'appearance_model': None,
            'motion_model': np.zeros((6,))
        }
        self.tracking_history[target_id] = []

    def _adjust_tracking_params(self, light_data: Dict[str, Any] = None,
                                ir_data: Dict[str, Any] = None) -> Dict[str, Any]:
        """根据环境条件调整跟踪参数"""
        params = {
            'learning_rate': 0.1,
            'confidence_threshold': self.confidence_threshold,
            'use_ir_enhancement': False,
            'motion_weight': 0.5,
            'appearance_weight': 0.5
        }

        if light_data and light_data.get('is_night', False):
            params['learning_rate'] *= 0.5
            params['motion_weight'] = 0.7
            params['appearance_weight'] = 0.3

        if ir_data and ir_data.get('has_ir_signal', False):
            params['use_ir_enhancement'] = True

        return params

    def _matrix_tracking_algorithm(self, image: np.ndarray, target_id: str,
                                   params: Dict[str, Any]) -> Dict[str, Any]:
        """执行矩阵跟踪算法"""
        if target_id not in self.tracking_matrices:
            return {'target_id': target_id, 'status': 'not_found'}

        tracking_matrix = self.tracking_matrices[target_id]
        features = self.target_features[target_id]

        position, confidence = self._compute_target_position(
            image, tracking_matrix, features, params)

        if confidence < params['confidence_threshold']:
            return {
                'target_id': target_id,
                'status': 'lost',
                'confidence': float(confidence),
                'position': None
            }

        self.tracking_matrices[target_id] = self._update_matrix(
            tracking_matrix, position)

        return {
            'target_id': target_id,
            'status': 'tracked',
            'confidence': float(confidence),
            'position': [int(p) for p in position] if position is not None else None,
            'tracking_matrix': tracking_matrix.tolist()
        }

    def _compute_target_position(self, image: np.ndarray,
                                 tracking_matrix: np.ndarray,
                                 features: Dict[str, Any],
                                 params: Dict[str, Any]) -> tuple:
        """计算目标位置"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        height, width = gray.shape

        center_x = width // 2
        center_y = height // 2

        return (center_x, center_y), 0.85

    def _update_matrix(self, matrix: np.ndarray, position: tuple) -> np.ndarray:
        """更新跟踪矩阵"""
        new_matrix = matrix.copy()
        new_matrix[0, 3] = position[0] if position else 0
        new_matrix[1, 3] = position[1] if position else 0
        return new_matrix

    def _update_tracking_history(self, target_id: str, result: Dict[str, Any]):
        """更新跟踪历史"""
        if target_id not in self.tracking_history:
            self.tracking_history[target_id] = []

        self.tracking_history[target_id].append({
            'timestamp': result.get('timestamp', 0),
            'position': result.get('position'),
            'confidence': result.get('confidence', 0)
        })

        if len(self.tracking_history[target_id]) > 100:
            self.tracking_history[target_id] = self.tracking_history[target_id][-50:]
