# -*- coding: utf-8 -*-
"""
振子场编码器 — OscillatorFieldEncoder

将图像/帧编码为振子场（振幅+相位），用于高效视频理解和生成。
"""


from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np


class OscillatorFieldEncoder:
    """
    振子场编码器 — 将图像/帧编码为振子场

    编码过程:
    1. 图像特征 → 振幅（强度）
    2. 图像梯度 → 相位（方向）
    3. 光流场 → 额外相位漂移

    优势:
    - 单次编码代替逐帧编码
    - 振子场演化自然捕捉时间动态
    - 理论压缩率 2-4x（相位+振幅 vs 原始像素）
    """

    def __init__(self, coupling: float = 0.5, steps: int = 3):
        self.coupling = coupling
        self.steps = steps

    def encode_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        将单帧编码为振子场

        Args:
            frame: [H, W, C] 或 [H, W] 图像

        Returns:
            (amplitude, phase): 振幅场和相位场
        """
        if frame.ndim == 2:
            frame = frame[:, :, np.newaxis]

        # 振幅 = 特征强度（L2范数）
        amplitude = np.sqrt(np.sum(frame**2, axis=-1, keepdims=True) + 1e-8)
        amplitude = np.clip(amplitude / (np.max(amplitude) + 1e-8), 0.0, 1.0)

        # 相位 = 图像梯度方向（边缘方向）
        if frame.shape[-1] >= 2:
            phase = np.arctan2(frame[..., 1:2], frame[..., 0:1] + 1e-8)
        else:
            # 用梯度方向作为相位
            grad_x = np.gradient(frame[..., 0], axis=1)
            grad_y = np.gradient(frame[..., 0], axis=0)
            phase = np.arctan2(grad_y, grad_x)[:, :, np.newaxis]

        return amplitude.astype(np.float32), phase.astype(np.float32)

    def encode_video(self, frames: List[np.ndarray],
                     flow_fields: Optional[List[np.ndarray]] = None,
                     flow_influence: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
        """
        将视频序列编码为统一的振子场

        核心思想：所有帧共享一个振子场，用相位演化捕捉时间动态

        Args:
            frames: 视频帧列表
            flow_fields: 光流场列表（可选）

        Returns:
            (amplitude, phase_sequence): 振幅场（静态）+ 相位序列（动态）
        """
        n_frames = len(frames)
        h, w = frames[0].shape[:2]

        # 第一帧作为振幅基准
        amplitude, phase0 = self.encode_frame(frames[0])

        # 相位序列
        phase_sequence = np.zeros((n_frames, h, w, 1), dtype=np.float32)
        phase_sequence[0] = phase0

        # 如果有光流，用光流驱动相位演化
        if flow_fields and len(flow_fields) > 0:
            for i, flow in enumerate(flow_fields[:n_frames-1]):
                if flow.ndim == 3 and flow.shape[0] == 2:
                    flow_u, flow_v = flow[0], flow[1]
                else:
                    flow_u = flow[:, :, 0] if flow.ndim == 3 else flow
                    flow_v = flow[:, :, 1] if flow.ndim == 3 else np.zeros_like(flow_u)

                # 光流角度 → 相位漂移
                flow_angle = np.arctan2(flow_v, flow_u)
                flow_mag = np.sqrt(flow_u**2 + flow_v**2)
                flow_weight = np.clip(flow_mag / (np.mean(flow_mag) + 1e-8), 0.0, 2.0)

                phase_drift = flow_influence * flow_weight * flow_angle
                phase_sequence[i+1] = np.mod(phase_sequence[i] + phase_drift[:, :, np.newaxis], 2*math.pi)
        else:
            # 无光流时，用 Kuramoto 演化预测相位
            for i in range(1, n_frames):
                # 邻域相位同步
                kernel = np.ones((3, 3, 1), dtype=np.float32) / 9.0
                neighbor = self._conv2d(phase_sequence[i-1], kernel)
                sync_force = self.coupling * np.sin(neighbor - phase_sequence[i-1])

                phase_sequence[i] = np.mod(phase_sequence[i-1] + sync_force, 2*math.pi)

        return amplitude, phase_sequence

    @staticmethod
    def _conv2d(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """简单 2D 卷积"""
        h, w = arr.shape[:2]
        kh, kw = kernel.shape[:2]
        pad_h, pad_w = kh // 2, kw // 2
        padded = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode='edge')
        result = np.zeros_like(arr)
        for i in range(kh):
            for j in range(kw):
                result += kernel[i, j, 0] * padded[i:i+h, j:j+w]
        return result

    def decode_frame(self, amplitude: np.ndarray, phase: np.ndarray) -> np.ndarray:
        """
        从振子场重建帧

        amplitude × cos(phase) → 实部
        amplitude × sin(phase) → 虚部（可作为第二通道）
        """
        real = amplitude * np.cos(phase)
        imag = amplitude * np.sin(phase)

        # 合并为 RGB（假设单通道振幅）
        if amplitude.shape[-1] == 1:
            frame = np.concatenate([
                real,
                imag,
                amplitude  # 第三通道用振幅本身
            ], axis=-1)
        else:
            frame = np.concatenate([real, imag], axis=-1)

        return np.clip(frame * 255, 0, 255).astype(np.uint8)
