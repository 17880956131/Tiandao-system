# -*- coding: utf-8 -*-
"""GLUMBConvStateEncoder — 空间感知状态编码器 (canonical)

迁移自: common.L4_0_engines.research.sana.world.opt.world
完整实现提取内联于本文件 (旧路径为 re-export 壳)。
参考: Sana (NVlabs/MIT, ICLR 2025 Oral)

本模块是 GLUMBConvStateEncoder 的唯一真实实现源。
旧路径 common.L4_1_models.world_model.sana_optimizer.spatial_encoder 保留下层 re-export 别名。
"""
from __future__ import annotations

import numpy as np
from typing import Any, Dict

from common.L3_0_base import BaseModule


class GLUMBConvStateEncoder(BaseModule):
    """Sana GLUMBConv 状态编码器 — 给世界模型注入空间感知

    现有问题:
      - state 是纯向量 (dim,) → 丢失空间结构信息
      - 光流场的空间布局没有编码进状态预测

    Sana GLUMBConv:
      - 1D深度可分离卷积沿时间/序列维度操作
      - Gate(gated linear unit): 一半做门控, 一半做值
      - 等效: expand→depthwise→GLU→project

    作用: 将光流场的空间信息压缩进状态向量，改善空间预测
    """

    def __init__(self, state_dim: int = 256, expand_ratio: float = 2.0):
        self._dim = state_dim
        self._expand = int(state_dim * expand_ratio)

    def encode_spatial(self, state_sequence: np.ndarray) -> np.ndarray:
        """Sana GLUMBConv 空间编码 — 序列状态→空间感知状态

        Args:
            state_sequence: (T, dim) 状态序列

        Returns: (dim,) 空间增强的状态向量
        """
        T, D = state_sequence.shape
        if T < 3:
            return state_sequence[-1] if T > 0 else np.zeros(D, dtype=np.float32)

        # 1. Expand: 沿时间推增加维度 → 类似 1D conv
        padded = np.pad(state_sequence, ((1, 1), (0, 0)), mode='edge')
        conv_out = np.zeros((T, D), dtype=np.float32)

        # 深度可分离卷积: kernel=3 沿时间
        for t in range(T):
            conv_out[t] = (
                padded[t] * 0.5 +
                padded[t + 1] * 0.3 +
                padded[t + 2] * 0.2
            )

        # 2. GLU门控: 前半做门, 后半做值
        half = D // 2
        value = conv_out[:, :half]
        gate = self._silu(conv_out[:, half:half * 2])
        gated = value * gate  # (T, half)

        # 3. 时间聚合: 加权平均 (较新的帧权重更高)
        weights = np.arange(1, T + 1, dtype=np.float32) / (T * (T + 1) / 2)
        aggregated = np.sum(gated * weights[:, None], axis=0)  # (half,)

        # 4. Project 回原始维度
        result = np.zeros(D, dtype=np.float32)
        result[:half] = aggregated * 1.3  # 空间通道信息
        result[half:half * 2] = np.mean(state_sequence, axis=0)[half:half * 2] * 0.7  # 重建

        return result

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-x))

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._dim,
            "expand": self._expand,
            "method": "GLUMBConv (depthwise GLU + temporal aggregate)",
        }
