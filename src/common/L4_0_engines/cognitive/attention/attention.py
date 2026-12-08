# -*- coding: utf-8 -*-
"""注意力系统 - 子模块5"""

import numpy as np
import logging
from typing import Dict, Any
from common.L3_0_base import BaseModule


class AttentionSystem(BaseModule):
    """注意力系统"""

    def __init__(self, num_heads=4, dim=64):
        self.logger = logging.getLogger(__name__)
        self.num_heads = num_heads
        self.dim = dim
        self.attention_weights = np.ones(num_heads) / num_heads
        self.focus_position = (0.0, 0.0)
        self.focus_intensity = 0.0
        self.attention_map = np.ones((8, 8)) * 0.1
        self.logger.info("注意力系统初始化完成: %d头", num_heads)

    def compute_attention(self, features: np.ndarray) -> np.ndarray:
        """计算注意力权重"""
        if features.ndim == 1:
            features = features.reshape(1, -1)
        n, d = features.shape
        Q = features @ np.random.randn(d, self.dim)
        K = features @ np.random.randn(d, self.dim)
        V = features @ np.random.randn(d, self.dim)
        scores = Q @ K.T / np.sqrt(self.dim)
        attn = self._softmax(scores, axis=-1)
        output = attn @ V
        self.attention_weights = attn.mean(axis=0) if n > 1 else attn[0]
        return output

    def _softmax(self, x, axis=-1):
        x_max = np.max(x, axis=axis, keepdims=True)
        e_x = np.exp(x - x_max)
        return e_x / np.sum(e_x, axis=axis, keepdims=True)

    def set_focus(self, position, intensity):
        self.focus_position = position
        self.focus_intensity = np.clip(intensity, 0.0, 1.0)
        x, y = position
        cx = max(0, min(7, int(x / 80)))
        cy = max(0, min(7, int(y / 60)))
        self.attention_map[cy, cx] = intensity

    def get_attention_map(self) -> np.ndarray:
        return self.attention_map.copy()

    def apply_attention_decay(self, decay=0.95):
        self.attention_map *= decay

    def get_focus_info(self) -> Dict[str, Any]:
        return {
            'position': self.focus_position,
            'intensity': self.focus_intensity,
            'weights': self.attention_weights.tolist()
        }

    def reset(self):
        self.attention_weights = np.ones(self.num_heads) / self.num_heads
        self.attention_map = np.ones((8, 8)) * 0.1
        self.focus_position = (0.0, 0.0)
        self.focus_intensity = 0.0


__all__ = ['AttentionSystem']
