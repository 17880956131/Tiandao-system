#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元学习特征包 - 滑动窗口衰减积分器
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import numpy as np
from typing import Dict, List, Optional, Any
import time


class SlidingWindowDecayIntegrator(ToolBase):
    """滑动窗口衰减积分器"""

    def __init__(self, window_size: int = 100, decay_rate: float = 0.99):
        self.window_size = window_size
        self.decay_rate = decay_rate

        self.windows: Dict[str, List[Tuple[float, np.ndarray]]] = {}

    def add_sample(self, feature_name: str, value: np.ndarray,
                   timestamp: Optional[float] = None):
        """
        添加样本到滑动窗口

        Args:
          feature_name: 特征名称
          value: 特征值
          timestamp: 时间戳
        """
        if timestamp is None:
            timestamp = time.time()

        if feature_name not in self.windows:
            self.windows[feature_name] = []

        # 添加新样本
        self.windows[feature_name].append((timestamp, value))

        # 限制窗口大小
        while len(self.windows[feature_name]) > self.window_size:
            self.windows[feature_name].pop(0)

    def compute_integral(self, feature_name: str) -> np.ndarray:
        """
        计算衰减积分

        Args:
          feature_name: 特征名称

        Returns:
          积分结果
        """
        if feature_name not in self.windows or not self.windows[feature_name]:
            return np.array([])

        window = self.windows[feature_name]
        n = len(window)

        integral = np.zeros_like(window[0][1], dtype=np.float64)

        # 应用衰减权重
        for i, (_, value) in enumerate(window):
            weight = self.decay_rate ** (n - i - 1)
            integral += value * weight

        return integral

    def get_window_stats(self, feature_name: str) -> Dict[str, Any]:
        """
        获取窗口统计信息

        Args:
          feature_name: 特征名称

        Returns:
          统计信息字典
        """
        if feature_name not in self.windows or not self.windows[feature_name]:
            return {}

        window = self.windows[feature_name]
        values = np.array([v for _, v in window])

        return {
            'window_size': len(window),
            'mean': np.mean(values, axis=0).tolist(),
            'std': np.std(values, axis=0).tolist(),
            'min': np.min(values, axis=0).tolist(),
            'max': np.max(values, axis=0).tolist()
        }

    def clear_window(self, feature_name: str):
        """清除指定特征的窗口"""
        if feature_name in self.windows:
            self.windows[feature_name] = []

    def clear_all(self):
        """清除所有窗口"""
        self.windows.clear()
