# -*- coding: utf-8 -*-
"""注意力调制 Mixin — 注意力调制矩阵生成"""

import numpy as np


from common.L3_0_base import BaseModule
class AttentionModulationMixin(BaseModule):
    """注意力调制矩阵生成能力"""

    def generate_attention_modulation(self, sequence_length: int) -> np.ndarray:
        """生成注意力调制矩阵 [sequence_length, sequence_length]"""
        awareness_level = self.consciousness_state.get('awareness_level', 0.5)
        focus_intensity = self.consciousness_state.get('focus_intensity', 0.5)
        attention_spread = self.consciousness_state.get('attention_spread', 0.4)
        modulation = np.zeros((sequence_length, sequence_length))
        for i in range(sequence_length):
            for j in range(sequence_length):
                distance = abs(i - j)
                distance_factor = np.exp(-distance * attention_spread)
                position_factor = 1.0 - (abs(i - sequence_length // 2) / (sequence_length // 2))
                modulation[i, j] = awareness_level * focus_intensity * distance_factor * position_factor
        return modulation