#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元学习特征包 - 时间切片管理器
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import numpy as np
from typing import Dict, List, Optional, Any
import uuid
import time
import threading

from .types import FeatureSlice, WeightSlice


class TemporalSliceManager(ToolBase):
    """时间切片管理器"""

    def __init__(self, max_slices: int = 1000):
        self.max_slices = max_slices
        self.feature_slices: List[FeatureSlice] = []
        self.weight_slices: List[WeightSlice] = []

        self._slice_lock = threading.Lock()

    def create_feature_slice(self, feature_name: str, data: np.ndarray,
                             metadata: Optional[Dict[str, Any]] = None) -> FeatureSlice:
        """
        创建特征切片

        Args:
          feature_name: 特征名称
          data: 特征数据
          metadata: 元数据

        Returns:
          特征切片
        """
        slice_id = f"feat_{int(time.time() * 1e9)}_{uuid.uuid4().hex[:8]}"

        slice_obj = FeatureSlice(
            slice_id=slice_id,
            feature_name=feature_name,
            timestamp=time.time(),
            data=data,
            metadata=metadata or {}
        )

        with self._slice_lock:
            self.feature_slices.append(slice_obj)

            # 限制切片数量
            while len(self.feature_slices) > self.max_slices:
                self.feature_slices.pop(0)

        return slice_obj

    def create_weight_slice(self, layer_name: str, weights: np.ndarray,
                            gradients: Optional[np.ndarray] = None,
                            metadata: Optional[Dict[str, Any]] = None) -> WeightSlice:
        """
        创建权重切片

        Args:
          layer_name: 层名称
          weights: 权重数据
          gradients: 梯度数据
          metadata: 元数据

        Returns:
          权重切片
        """
        slice_id = f"weight_{int(time.time() * 1e9)}_{uuid.uuid4().hex[:8]}"

        slice_obj = WeightSlice(
            slice_id=slice_id,
            layer_name=layer_name,
            timestamp=time.time(),
            weights=weights,
            gradients=gradients,
            metadata=metadata or {}
        )

        with self._slice_lock:
            self.weight_slices.append(slice_obj)

            # 限制切片数量
            while len(self.weight_slices) > self.max_slices:
                self.weight_slices.pop(0)

        return slice_obj

    def get_feature_slices_by_name(self, feature_name: str) -> List[FeatureSlice]:
        """获取指定特征的所有切片"""
        return [s for s in self.feature_slices if s.feature_name == feature_name]

    def get_weight_slices_by_layer(self, layer_name: str) -> List[WeightSlice]:
        """获取指定层的所有权重切片"""
        return [s for s in self.weight_slices if s.layer_name == layer_name]

    def get_slices_in_time_range(self, start_time: float, end_time: float) -> Dict[str, List[Any]]:
        """获取时间范围内的切片"""
        feature_in_range = [s for s in self.feature_slices
                            if start_time <= s.timestamp <= end_time]
        weight_in_range = [s for s in self.weight_slices
                           if start_time <= s.timestamp <= end_time]

        return {
            'feature_slices': feature_in_range,
            'weight_slices': weight_in_range
        }

    def clear_slices(self):
        """清除所有切片"""
        with self._slice_lock:
            self.feature_slices.clear()
            self.weight_slices.clear()


class TemporalNavigator(ToolBase):
    """时间导航器"""

    def __init__(self, slice_manager: TemporalSliceManager):
        self.slice_manager = slice_manager
        self.current_time: Optional[float] = None
        self.navigation_history: List[float] = []

    def navigate_to(self, timestamp: float):
        """导航到指定时间点"""
        self.current_time = timestamp
        self.navigation_history.append(timestamp)

        # 限制历史记录
        if len(self.navigation_history) > 50:
            self.navigation_history.pop(0)

    def get_current_slices(self) -> Dict[str, List[Any]]:
        """获取当前时间点附近的切片"""
        if self.current_time is None:
            return {'feature_slices': [], 'weight_slices': []}

        # 获取当前时间前后1秒范围内的切片
        return self.slice_manager.get_slices_in_time_range(
            self.current_time - 1.0,
            self.current_time + 1.0
        )

    def navigate_forward(self, delta: float = 1.0):
        """向前导航"""
        if self.current_time is None:
            self.current_time = time.time()
        else:
            self.current_time += delta

        self.navigation_history.append(self.current_time)

    def navigate_backward(self, delta: float = 1.0):
        """向后导航"""
        if self.current_time is None:
            self.current_time = time.time()
        else:
            self.current_time -= delta

        self.navigation_history.append(self.current_time)

    def get_navigation_history(self) -> List[float]:
        """获取导航历史"""
        return self.navigation_history.copy()

    def reset(self):
        """重置导航器"""
        self.current_time = None
        self.navigation_history.clear()
