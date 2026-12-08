# -*- coding: utf-8 -*-
"""注意力偏置矩阵生成 Mixin"""

import numpy as np
from typing import Dict, Any


from common.L3_0_base import BaseModule
class AttentionBiasMixin(BaseModule):
    """偏置矩阵生成 + 意识状态管理"""

    def generate_reflection_bias_matrix(self, sequence_length: int,
                                        use_optimized: bool = True) -> np.ndarray:
        """生成反思偏置矩阵"""
        if sequence_length <= 5:
            return self._generate_simple_bias_matrix(sequence_length)
        reflection_intensity = self.system_state.get('reflection_intensity', 0.5)
        consciousness_level = self.system_state.get('consciousness_level', 0.7)
        bias_strength = (reflection_intensity * consciousness_level *
                         self.reflection_bias_config['max_bias_strength'] * 0.6)
        if use_optimized:
            return self._generate_optimized_bias_matrix(sequence_length, bias_strength)
        else:
            return self._generate_original_bias_matrix(sequence_length, bias_strength)

    def _generate_simple_bias_matrix(self, sequence_length: int) -> np.ndarray:
        """生成简化的偏置矩阵（短序列快速计算）"""
        bias = np.zeros((sequence_length, sequence_length))
        for i in range(sequence_length):
            for j in range(sequence_length):
                bias[i, j] = 0.1 * np.exp(-0.5 * abs(i - j))
        return bias

    def _generate_optimized_bias_matrix(self, sequence_length: int,
                                        bias_strength: float) -> np.ndarray:
        """生成优化的偏置矩阵（向量化操作）"""
        positions = np.arange(sequence_length)
        i_matrix = np.arange(sequence_length).reshape(-1, 1)
        j_matrix = np.arange(sequence_length).reshape(1, -1)
        distance_matrix = np.abs(i_matrix - j_matrix)
        distance_factors = np.exp(-distance_matrix * 0.1)
        center_pos = sequence_length // 2
        position_factors = 1.0 - np.abs(positions - center_pos) / max(center_pos, 1)
        position_matrix = position_factors.reshape(-1, 1) * position_factors.reshape(1, -1)
        reflection_bias = bias_strength * distance_factors * position_matrix
        max_bias = self.reflection_bias_config['max_bias_strength'] * 0.7
        reflection_bias = np.clip(reflection_bias, -max_bias, max_bias)
        return reflection_bias

    def _generate_original_bias_matrix(self, sequence_length: int,
                                       bias_strength: float) -> np.ndarray:
        """生成原始的偏置矩阵（备用方法）"""
        self.consciousness_state.get('awareness_level', 0.7)
        self.consciousness_state.get('focus_intensity', 0.6)
        attention_spread = self.consciousness_state.get('attention_spread', 0.4)
        reflection_bias = np.zeros((sequence_length, sequence_length))
        positions = np.arange(sequence_length)
        center_pos = sequence_length // 2
        for i in range(sequence_length):
            distances = np.abs(positions - i)
            distance_factors = np.exp(-distances * attention_spread)
            position_factors = 1.0 - np.abs(positions - center_pos) / max(center_pos, 1)
            reflection_bias[i] = bias_strength * distance_factors * position_factors
        return reflection_bias

    def update_consciousness_state(self, updates: Dict[str, float]):
        """更新认知意识状态"""
        for key, value in updates.items():
            if key in self.consciousness_state:
                self.consciousness_state[key] = np.clip(value, 0.0, 1.0)
        awareness_level = self.consciousness_state.get('awareness_level', 0.5)
        focus_intensity = self.consciousness_state.get('focus_intensity', 0.5)
        self.system_state['consciousness_level'] = (awareness_level + focus_intensity) / 2

    def get_consciousness_state(self) -> Dict[str, float]:
        """获取认知意识状态"""
        return self.consciousness_state.copy()

    def get_reflection_bias_config(self) -> Dict[str, Any]:
        """获取反思偏置配置"""
        return self.reflection_bias_config.copy()

    def update_reflection_bias_config(self, updates: Dict[str, Any]):
        """更新反思偏置配置"""
        for key, value in updates.items():
            if key in self.reflection_bias_config:
                self.reflection_bias_config[key] = value