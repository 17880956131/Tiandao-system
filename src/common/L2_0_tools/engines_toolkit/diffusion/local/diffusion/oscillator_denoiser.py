# -*- coding: utf-8 -*-
"""
振子动力学去噪器 — 基于 Kuramoto 耦合振子模型的高效去噪

从 engine.py 拆分出来的独立模块。
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

from typing import Any, Dict, Optional, Union

import numpy as np

from common.L2_0_tools.engines_toolkit.diffusion.local.diffusion._types import NoiseSchedule


class OscillatorDenoiser(ToolBase):
    """
    振子动力学去噪器 — 基于 Kuramoto 耦合振子模型的高效去噪

    核心原理:
      每个像素视为一个振子 (振幅=像素强度, 相位=噪声模式)
      通过相位同步 (Kuramoto 演化) 实现噪声消除
      光流驱动相位漂移引导去噪方向

    对比传统去噪:
      - 传统去噪: 局部滤波 / 非局部均值 (O(N·k²) 或 O(N²))
      - 振子去噪: 相位演化 + 邻域同步 (O(N·steps), steps通常=3-5)

    三种模式:
      - "phase_sync":    纯相位同步去噪 (最快)
      - "flow_guided":   光流引导的振子去噪 (视频用)
      - "amplitude_adapt": 振幅自适应去噪 (质量最好)
    """

    def __init__(self, mode: str = "phase_sync",
                 coupling_strength: float = 0.6,
                 evolution_steps: int = 4,
                 flow_influence: float = 0.3):
        self.mode = mode
        self.coupling_strength = coupling_strength
        self.evolution_steps = evolution_steps
        self.flow_influence = flow_influence
        self._phase: Optional[np.ndarray] = None
        self._amplitude: Optional[np.ndarray] = None
        self._flow_u: Optional[np.ndarray] = None
        self._flow_v: Optional[np.ndarray] = None

    def set_flow_condition(self, flow_u: np.ndarray, flow_v: np.ndarray):
        """设置光流条件（视频去噪用）"""
        self._flow_u = flow_u
        self._flow_v = flow_v

    def predict_x0(self, x_t: np.ndarray,
                   t: Union[int, np.ndarray],
                   schedule: NoiseSchedule) -> np.ndarray:
        """
        预测干净图像 x0 — 振子去噪版本

        工作流程:
          1. 噪声图像 → 振子场 (振幅+相位)
          2. 光流驱动相位漂移 (如果有光流)
          3. Kuramoto 相位演化 (去噪 = 相位同步)
          4. 从振子场重建干净图像
        """
        h, w = x_t.shape[:2]
        c = x_t.shape[2] if x_t.ndim == 3 else 1

        # 1. 初始化振子场
        if x_t.ndim == 2:
            x_3d = x_t[:, :, np.newaxis]
        else:
            x_3d = x_t

        # 振幅 = 像素强度 (归一化)
        amplitude = np.clip(x_3d, 0.0, 1.0).astype(np.float32)

        # 相位 = 噪声模式 (从高频分量提取)
        phase = self._extract_noise_phase(x_3d)

        # 2. 光流驱动相位漂移 (如果有光流条件)
        if self.mode in ("flow_guided", "amplitude_adapt") and self._flow_u is not None:
            phase = self._apply_flow_drift(phase, self._flow_u, self._flow_v)

        # 3. Kuramoto 相位演化 (核心去噪步骤)
        alpha_bar = float(np.mean(schedule.alphas_cumprod[t])) if isinstance(t, (int, np.integer)) else float(np.mean(schedule.alphas_cumprod[t[0]]))
        noise_level = 1.0 - alpha_bar

        # 噪声越大，演化步数越多 (自适应)
        adaptive_steps = max(1, int(self.evolution_steps * noise_level * 2))

        for _ in range(adaptive_steps):
            phase = self._kuramoto_evolve(phase, amplitude, self.coupling_strength)

        # 4. 振幅自适应调整 (如果是 amplitude_adapt 模式)
        if self.mode == "amplitude_adapt":
            amplitude = self._adapt_amplitude(amplitude, phase, noise_level)

        # 5. 从振子场重建图像
        x0_pred = self._reconstruct_from_oscillators(amplitude, phase, x_3d, alpha_bar)

        if x_t.ndim == 2:
            x0_pred = x0_pred[:, :, 0]

        return np.clip(x0_pred, 0.0, 1.0)

    def _extract_noise_phase(self, x: np.ndarray) -> np.ndarray:
        """从噪声图像中提取相位（噪声模式编码）"""
        h, w, c = x.shape

        # 用局部差异作为相位（高频=噪声）
        phase = np.zeros_like(x)
        for ch in range(c):
            # 水平梯度
            grad_x = np.zeros((h, w), dtype=np.float32)
            grad_x[:, 1:] = x[:, 1:, ch] - x[:, :-1, ch]
            # 垂直梯度
            grad_y = np.zeros((h, w), dtype=np.float32)
            grad_y[1:, :] = x[1:, :, ch] - x[:-1, :, ch]
            # 梯度方向 = 相位
            phase[:, :, ch] = np.arctan2(grad_y, grad_x + 1e-8)

        return phase

    def _apply_flow_drift(self, phase: np.ndarray,
                          flow_u: np.ndarray, flow_v: np.ndarray) -> np.ndarray:
        """光流驱动相位漂移"""
        flow_angle = np.arctan2(flow_v, flow_u)
        flow_mag = np.sqrt(flow_u**2 + flow_v**2)

        flow_weight = np.clip(flow_mag / (np.mean(flow_mag) + 1e-8), 0.0, 2.0)

        phase_shift = self.flow_influence * flow_weight * flow_angle
        if phase_shift.ndim == 2:
            phase_shift = phase_shift[:, :, np.newaxis]

        return np.mod(phase + phase_shift, 2 * np.pi)

    def _kuramoto_evolve(self, phase: np.ndarray, amplitude: np.ndarray,
                         coupling: float) -> np.ndarray:
        """
        Kuramoto 相位演化一步

        dθ_i/dt = ω_i + K/N Σ_j sin(θ_j - θ_i)

        简化版本: 用邻域平均相位差替代全局求和
        """
        # 邻域平均相位 (3x3)
        neighbor_phase = self._local_mean_phase(phase)

        # Kuramoto 耦合力
        sync_force = coupling * np.sin(neighbor_phase - phase)

        # 振幅加权: 强振幅振子对弱振幅振子影响更大
        amp_weight = self._local_mean(amplitude, 3)
        sync_force = sync_force * (0.5 + 0.5 * amp_weight)

        # 自然频率 = 振幅梯度 (高振幅区域演化更快)
        natural_freq = np.gradient(amplitude, axis=0) + np.gradient(amplitude, axis=1)
        natural_freq = natural_freq * 0.1

        return np.mod(phase + natural_freq + sync_force, 2 * np.pi)

    @staticmethod
    def _local_mean_phase(phase: np.ndarray) -> np.ndarray:
        """局部平均相位（考虑相位周期性）"""
        # 用复数平均处理相位周期性
        real = np.cos(phase)
        imag = np.sin(phase)

        real_avg = OscillatorDenoiser._local_mean(real, 3)
        imag_avg = OscillatorDenoiser._local_mean(imag, 3)

        return np.arctan2(imag_avg, real_avg)

    @staticmethod
    def _local_mean(arr: np.ndarray, size: int = 3) -> np.ndarray:
        """局部均值滤波"""
        kernel = np.ones((size, size), dtype=np.float32) / (size * size)
        if arr.ndim == 2:
            return OscillatorDenoiser._conv2d_single(arr, kernel)
        result = np.zeros_like(arr)
        for c in range(arr.shape[2]):
            result[:, :, c] = OscillatorDenoiser._conv2d_single(arr[:, :, c], kernel)
        return result

    @staticmethod
    def _conv2d_single(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """单通道 2D 卷积"""
        h, w = arr.shape
        kh, kw = kernel.shape
        pad_h, pad_w = kh // 2, kw // 2
        padded = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
        result = np.zeros_like(arr)
        for i in range(kh):
            for j in range(kw):
                result += kernel[i, j] * padded[i:i+h, j:j+w]
        return result

    def _adapt_amplitude(self, amplitude: np.ndarray, phase: np.ndarray,
                         noise_level: float) -> np.ndarray:
        """振幅自适应调整 — 根据相位同步程度调整振幅"""
        # 计算局部相位方差（同步程度）
        phase_var = self._local_phase_variance(phase)

        # 同步度高 = 方差小 = 信号强 = 保留振幅
        # 同步度低 = 方差大 = 噪声强 = 衰减振幅
        sync_strength = 1.0 / (phase_var + 0.5)
        sync_strength = np.clip(sync_strength, 0.3, 1.2)

        # 噪声越大，衰减越强
        adapt_factor = 1.0 - noise_level * 0.3
        adapt_factor = np.clip(adapt_factor * sync_strength, 0.5, 1.2)

        return amplitude * adapt_factor

    def _local_phase_variance(self, phase: np.ndarray) -> np.ndarray:
        """局部相位方差"""
        # 用复数距离近似方差
        real = np.cos(phase)
        imag = np.sin(phase)

        real_avg = self._local_mean(real, 5)
        imag_avg = self._local_mean(imag, 5)

        # 平均向量长度 = 同步程度 (1=完全同步, 0=完全随机)
        sync_mag = np.sqrt(real_avg**2 + imag_avg**2)

        # 方差 ≈ 1 - 同步程度
        return 1.0 - sync_mag

    def _reconstruct_from_oscillators(self, amplitude: np.ndarray, phase: np.ndarray,
                                      original: np.ndarray, alpha_bar: float) -> np.ndarray:
        """从振子场重建干净图像"""
        # 相位同步程度越高，越信任振子重建
        phase_var = self._local_phase_variance(phase)
        sync_confidence = np.clip(1.0 - phase_var, 0.2, 0.9)

        # 振子重建: 振幅 × cos(相位) 作为去噪估计的调制
        oscillator_component = amplitude * (0.5 + 0.5 * np.cos(phase))

        # 原始图像的局部均值 (传统去噪基线)
        baseline = self._local_mean(original, 5)

        # 融合: 高置信度用振子重建，低置信度用基线
        blend = sync_confidence * oscillator_component + (1 - sync_confidence) * baseline

        # 与扩散过程的 alpha_bar 融合
        result = alpha_bar * baseline + (1 - alpha_bar) * blend

        return result

    def get_stats(self) -> Dict[str, Any]:
        return {
            "type": "OscillatorDenoiser",
            "mode": self.mode,
            "coupling_strength": self.coupling_strength,
            "evolution_steps": self.evolution_steps,
            "flow_influence": self.flow_influence,
        }
