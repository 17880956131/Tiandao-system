#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元学习特征包 - 切片分析器
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import numpy as np
from typing import Dict, List, Any
import time

from .types import FeatureSlice, WeightSlice


class SliceAnalyzer(ToolBase):
    """切片分析器"""

    def __init__(self):
        self.analysis_history: List[Dict[str, Any]] = []

    def analyze_feature_slice(self, feature_slice: FeatureSlice) -> Dict[str, Any]:
        """
        分析特征切片

        Args:
         feature_slice: 特征切片

        Returns:
         分析结果
        """
        data = feature_slice.data

        analysis = {
            'slice_id': feature_slice.slice_id,
            'feature_name': feature_slice.feature_name,
            'timestamp': feature_slice.timestamp,
            'shape': data.shape,
            'mean': float(np.mean(data)),
            'std': float(np.std(data)),
            'min': float(np.min(data)),
            'max': float(np.max(data)),
            'norm': float(np.linalg.norm(data)),
            'sparsity': float(np.sum(data == 0) / data.size) if data.size > 0 else 0.0,
            'metadata': feature_slice.metadata
        }

        self.analysis_history.append({
            'timestamp': time.time(),
            'type': 'feature',
            'slice_id': feature_slice.slice_id
        })

        return analysis

    def analyze_weight_slice(self, weight_slice: WeightSlice) -> Dict[str, Any]:
        """
        分析权重切片

        Args:
         weight_slice: 权重切片

        Returns:
         分析结果
        """
        weights = weight_slice.weights

        analysis = {
            'slice_id': weight_slice.slice_id,
            'layer_name': weight_slice.layer_name,
            'timestamp': weight_slice.timestamp,
            'shape': weights.shape,
            'mean': float(np.mean(weights)),
            'std': float(np.std(weights)),
            'min': float(np.min(weights)),
            'max': float(np.max(weights)),
            'norm': float(np.linalg.norm(weights)),
            'has_gradients': weight_slice.gradients is not None,
            'metadata': weight_slice.metadata
        }

        if weight_slice.gradients is not None:
            grad_norm = float(np.linalg.norm(weight_slice.gradients))
            analysis['gradient_norm'] = grad_norm
            analysis['gradient_mean'] = float(np.mean(weight_slice.gradients))

        self.analysis_history.append({
            'timestamp': time.time(),
            'type': 'weight',
            'slice_id': weight_slice.slice_id
        })

        return analysis

    def compare_slices(self, slice1: Any, slice2: Any) -> Dict[str, Any]:
        """
        比较两个切片

        Args:
         slice1: 第一个切片
         slice2: 第二个切片

        Returns:
         比较结果
        """
        if isinstance(slice1, FeatureSlice) and isinstance(slice2, FeatureSlice):
            data1, data2 = slice1.data, slice2.data
            slice_type = 'feature'
        elif isinstance(slice1, WeightSlice) and isinstance(slice2, WeightSlice):
            data1, data2 = slice1.weights, slice2.weights
            slice_type = 'weight'
        else:
            return {'error': 'Incompatible slice types'}

        # 确保形状相同
        if data1.shape != data2.shape:
            return {'error': 'Different shapes'}

        return {
            'type': slice_type,
            'slice1_id': slice1.slice_id,
            'slice2_id': slice2.slice_id,
            'time_diff': abs(slice1.timestamp - slice2.timestamp),
            'mean_diff': float(np.abs(np.mean(data1) - np.mean(data2))),
            'norm_diff': float(np.abs(np.linalg.norm(data1) - np.linalg.norm(data2))),
            'correlation': float(np.corrcoef(data1.flatten(), data2.flatten())[0, 1]),
            'mse': float(np.mean((data1 - data2) ** 2))
        }

    def analyze_temporal_sequence(self, slices: List[Any]) -> Dict[str, Any]:
        """
        分析时间序列切片

        Args:
         slices: 切片列表（按时间排序）

        Returns:
         时间序列分析结果
        """
        if len(slices) < 2:
            return {'error': 'Need at least 2 slices for temporal analysis'}

        # 提取数据
        if isinstance(slices[0], FeatureSlice):
            data_array = np.array([s.data.flatten() for s in slices])
            timestamps = [s.timestamp for s in slices]
        elif isinstance(slices[0], WeightSlice):
            data_array = np.array([s.weights.flatten() for s in slices])
            timestamps = [s.timestamp for s in slices]
        else:
            return {'error': 'Unknown slice type'}

        # 计算时间导数
        time_diff = np.diff(timestamps)
        data_diff = np.diff(data_array, axis=0)
        velocity = data_diff / time_diff[:, np.newaxis]

        return {
            'n_slices': len(slices),
            'time_range': (timestamps[0], timestamps[-1]),
            'mean_velocity': float(np.mean(np.linalg.norm(velocity, axis=1))),
            'std_velocity': float(np.std(np.linalg.norm(velocity, axis=1))),
            'total_variation': float(np.sum(np.linalg.norm(data_diff, axis=1))),
            'drift_magnitude': float(np.linalg.norm(data_array[-1] - data_array[0]))
        }

    def get_analysis_history(self) -> List[Dict[str, Any]]:
        """获取分析历史"""
        return self.analysis_history.copy()

    def clear_history(self):
        """清除分析历史"""
        self.analysis_history.clear()
