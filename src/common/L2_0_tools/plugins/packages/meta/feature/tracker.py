#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元学习特征包 - 时间梯度追踪器
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import numpy as np
from typing import Dict, List, Optional, Any
import time
import threading

from .types import FeatureState, FeatureGradientTrajectory


class FeatureTemporalGradientTracker(ToolBase):
    """特征时间梯度追踪器"""

    def __init__(self, max_history_size: int = 1000, min_importance_threshold: float = 1e-6):
        self.max_history_size = max_history_size
        self.min_importance_threshold = min_importance_threshold

        self.feature_history: List[FeatureState] = []
        self.timestamps: List[float] = []
        self.trajectories: Dict[str, FeatureGradientTrajectory] = {}

        self.total_updates = 0
        self._stats_lock = threading.Lock()

    def update(self, feature_name: str, feature_vector: np.ndarray,
               gradient: np.ndarray, importance: float, variance: float):
        """
        更新特征梯度信息

        Args:
          feature_name: 特征名称
          feature_vector: 特征向量
          gradient: 梯度向量
          importance: 重要性分数
          variance: 方差
        """
        timestamp = time.time()

        state = FeatureState(
            timestamp=timestamp,
            feature_vector=feature_vector,
            gradient=gradient,
            importance=importance,
            variance=variance
        )

        with self._stats_lock:
            self.feature_history.append(state)
            self.timestamps.append(timestamp)
            self.total_updates += 1

            # 限制历史记录大小
            if len(self.feature_history) > self.max_history_size:
                self.feature_history.pop(0)
                self.timestamps.pop(0)

        # 更新梯度轨迹
        self._update_trajectory(feature_name, gradient, timestamp)

        return self._compute_update_stats(gradient, importance)

    def _update_trajectory(self, feature_name: str, gradient: np.ndarray, timestamp: float):
        """更新梯度轨迹"""
        if feature_name not in self.trajectories:
            self.trajectories[feature_name] = FeatureGradientTrajectory(
                feature_name=feature_name,
                timestamps=[timestamp],
                gradients=[gradient],
                gradient_magnitudes=[float(np.linalg.norm(gradient))],
                gradient_directions=[gradient /
                                     (np.linalg.norm(gradient) + 1e-8)],
                velocity=[0.0],
                acceleration=[0.0]
            )
        else:
            traj = self.trajectories[feature_name]
            traj.timestamps.append(timestamp)
            traj.gradients.append(gradient)
            traj.gradient_magnitudes.append(float(np.linalg.norm(gradient)))
            traj.gradient_directions.append(
                gradient / (np.linalg.norm(gradient) + 1e-8))

            # 计算速度(梯度变化率)
            if len(traj.gradients) >= 2:
                velocity = np.linalg.norm(gradient - traj.gradients[-2])
                traj.velocity.append(float(velocity))

                # 计算加速度(二阶导数)
                if len(traj.velocity) >= 2:
                    acceleration = traj.velocity[-1] - traj.velocity[-2]
                    traj.acceleration.append(float(acceleration))

    def _compute_update_stats(self, gradient: np.ndarray, importance: float) -> Dict[str, Any]:
        """计算更新统计"""
        grad_norm = float(np.linalg.norm(gradient))
        grad_direction = gradient / (grad_norm + 1e-8)

        return {
            'gradient_norm': grad_norm,
            'gradient_direction': grad_direction.tolist(),
            'importance': importance,
            'total_updates': self.total_updates,
            'history_size': len(self.feature_history)
        }

    def get_feature_gradient_tendency(self, feature_name: str) -> Optional[Dict[str, Any]]:
        """获取特征梯度趋势"""
        if feature_name not in self.trajectories:
            return None

        traj = self.trajectories[feature_name]

        if len(traj.gradients) < 2:
            return None

        # 计算趋势指标
        recent_gradients = traj.gradients[-10:]
        avg_gradient = np.mean(np.array(recent_gradients), axis=0)
        avg_norm = np.mean(traj.gradient_magnitudes[-10:])
        avg_velocity = np.mean(
            traj.velocity[-10:]) if len(traj.velocity) >= 10 else 0.0

        return {
            'feature_name': feature_name,
            'trajectory_length': len(traj.timestamps),
            'avg_gradient_norm': float(avg_norm),
            'avg_gradient_direction': avg_gradient.tolist(),
            'avg_velocity': avg_velocity,
            'last_update': traj.timestamps[-1]
        }

    def get_temporal_gradient_stats(self) -> Dict[str, Any]:
        """获取时间梯度统计"""
        if not self.feature_history:
            return {}

        gradients = np.array([s.gradient for s in self.feature_history])
        importances = np.array([s.importance for s in self.feature_history])

        return {
            'total_updates': self.total_updates,
            'history_size': len(self.feature_history),
            'mean_gradient_norm': float(np.mean([np.linalg.norm(g) for g in gradients])),
            'mean_importance': float(np.mean(importances)),
            'var_importance': float(np.var(importances)),
            'first_update': self.timestamps[0] if self.timestamps else 0,
            'last_update': self.timestamps[-1] if self.timestamps else 0
        }

    def get_gradient_covariance(self, feature_name: str) -> Optional[np.ndarray]:
        """获取梯度协方差矩阵"""
        if feature_name not in self.trajectories:
            return None

        traj = self.trajectories[feature_name]
        if len(traj.gradients) < 2:
            return None

        gradients = np.array(traj.gradients)
        return np.cov(gradients.T)

    def export_trajectory(self, feature_name: str) -> Optional[dict]:
        """导出特征轨迹"""
        if feature_name not in self.trajectories:
            return None

        return self.trajectories[feature_name].to_dict()
