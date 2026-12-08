#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元学习特征包 - 特征积分累积器
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import numpy as np
from typing import Dict, List, Optional, Any
import time
import threading



class FeatureIntegralAccumulator(ToolBase):
    """特征积分累积器"""

    def __init__(self, integration_window: int = 100, decay_factor: float = 0.95):
        self.integration_window = integration_window
        self.decay_factor = decay_factor

        self.accumulated_integrals: Dict[str, np.ndarray] = {}
        self.contributions: Dict[str, List[float]] = {}
        self.last_contribution_time: Dict[str, float] = {}

        self._integration_lock = threading.Lock()

    def integrate(self, feature_name: str, feature_vector: np.ndarray,
                  timestamp: Optional[float] = None):
        """
        累积特征向量

        Args:
          feature_name: 特征名称
          feature_vector: 特征向量
          timestamp: 时间戳(默认当前时间)
        """
        if timestamp is None:
            timestamp = time.time()

        with self._integration_lock:
            if feature_name not in self.accumulated_integrals:
                self.accumulated_integrals[feature_name] = np.zeros_like(
                    feature_vector, dtype=np.float64)
                self.contributions[feature_name] = []
                self.last_contribution_time[feature_name] = timestamp
            else:
                # 时间衰减
                time_diff = timestamp - \
                    self.last_contribution_time[feature_name]
                decay = self.decay_factor ** time_diff
                self.accumulated_integrals[feature_name] *= decay

                self.last_contribution_time[feature_name] = timestamp

            # 添加新贡献
            contribution = self._integrate_single(feature_name, feature_vector)
            self.contributions[feature_name].append(float(contribution))

            # 限制贡献历史大小
            if len(self.contributions[feature_name]) > self.integration_window:
                self.contributions[feature_name].pop(0)

        return contribution

    def _integrate_single(self, feature_name: str, feature_vector: np.ndarray) -> float:
        """积分单个特征向量"""
        self.accumulated_integrals[feature_name]

        # 使用梯形积分法
        if len(self.contributions[feature_name]) > 0:
            prev_contribution = self.contributions[feature_name][-1] if self.contributions[feature_name] else 0
            contribution = float(
                np.trapz([prev_contribution, np.linalg.norm(feature_vector)]))
        else:
            contribution = float(np.linalg.norm(feature_vector))

        self.accumulated_integrals[feature_name] += feature_vector * contribution

        return contribution

    def integrate_batch(self, features: List[Dict[str, Any]]):
        """
        批量积分特征

        Args:
          features: 特征列表,每个元素包含 'name', 'vector', 'timestamp'
        """
        results = []
        for feature in features:
            result = self.integrate(
                feature_name=feature['name'],
                feature_vector=feature['vector'],
                timestamp=feature.get('timestamp')
            )
            results.append({
                'feature_name': feature['name'],
                'contribution': result
            })
        return results

    def get_feature_contribution(self, feature_name: str) -> Optional[float]:
        """获取特征贡献度"""
        if feature_name not in self.contributions:
            return None

        if not self.contributions[feature_name]:
            return 0.0

        return float(np.mean(self.contributions[feature_name]))

    def get_integral_curve(self, feature_name: str) -> Optional[List[float]]:
        """获取积分曲线"""
        if feature_name not in self.contributions:
            return None

        return self.contributions[feature_name].copy()

    def reset_integral(self, feature_name: str):
        """重置指定特征的积分"""
        with self._integration_lock:
            if feature_name in self.accumulated_integrals:
                self.accumulated_integrals[feature_name] = np.zeros_like(
                    self.accumulated_integrals[feature_name])
                self.contributions[feature_name] = []
                self.last_contribution_time[feature_name] = time.time()

    def get_all_integrals(self) -> Dict[str, np.ndarray]:
        """获取所有累积积分"""
        return {k: v.copy() for k, v in self.accumulated_integrals.items()}
