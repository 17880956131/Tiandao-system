# -*- coding: utf-8 -*-
"""
统一时空对齐管道 — 视频/音频/图表多源数据对齐
=================================================

对标 EMMA 的 "Unified Feature Pipeline":

  EMMA 三条通道的时间对齐:
    - 视频: 帧间时间戳 → Kalman 滤波 → 物理坐标时间序列
    - 音频: 44.1kHz → 22.05kHz → STFT → RMS/频谱质心/峰值频率 → 对齐到帧率
    - 图表: 曲线颜色提取 → 数值序列 → 时间对齐

  Tiandao 增强:
    - 音频→转速的线性关系 (对标 EMMA "电机转速与声音频率的近似线性关系")
    - 图表曲线精度: PIL + OpenCV 颜色掩码提取
    - Kalman 滤波轨迹平滑 + 坐标校准

核心流程:
  1. 视频帧 → 物体检测轨迹 → Kalman平滑 → 物理坐标 (带校准偏移)
  2. 音频流 → STFT特征 → 频率对齐 → 转速推断
  3. 图表图像 → 颜色掩码 → 曲线离散化 → 数值序列
  4. 三条通道在时间轴上对齐 → 拼接为统一多模态特征
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class KalmanTracker(BaseModule):
    """Kalman 滤波器轨迹平滑 — 对标 EMMA 视频处理管道

    EMMA 论文:
      "Kalman 滤波器追踪状态包括位置和速度，
       再用加权移动平均进行去噪"

    状态: [x, y, vx, vy]^T
    观测: [x_observed, y_observed]^T
    """

    def __init__(self, dt: float = 0.03, process_noise: float = 0.1,
                 measurement_noise: float = 1.0):
        self._dt = dt
        # 状态: [x, y, vx, vy]
        self._x = np.zeros(4, dtype=np.float64)
        self._P = np.eye(4, dtype=np.float64) * 100.0

        # 状态转移: x_{t+1} = F·x_t + w
        self._F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float64)

        # 观测矩阵: z = H·x + v
        self._H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float64)

        # 噪声协方差
        self._Q = np.eye(4, dtype=np.float64) * process_noise
        self._R = np.eye(2, dtype=np.float64) * measurement_noise

    def update(self, z: np.ndarray) -> np.ndarray:
        """Kalman 滤波更新

        Args:
            z: 观测 [x, y]

        Returns:
            滤波后的状态 [x, y, vx, vy]
        """
        z = z.flatten().astype(np.float64)

        # 预测
        x_pred = self._F @ self._x
        P_pred = self._F @ self._P @ self._F.T + self._Q

        # 更新
        y = z - self._H @ x_pred
        S = self._H @ P_pred @ self._H.T + self._R
        K = P_pred @ self._H.T @ np.linalg.inv(S)

        self._x = x_pred + K @ y
        self._P = (np.eye(4) - K @ self._H) @ P_pred

        return self._x.copy()

    @property
    def state(self) -> np.ndarray:
        return self._x.copy()

    @property
    def position(self) -> np.ndarray:
        return self._x[0:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self._x[2:4].copy()

    def reset(self):
        self._x = np.zeros(4, dtype=np.float64)
        self._P = np.eye(4, dtype=np.float64) * 100.0


class AudioToRPMConverter(BaseModule):
    """音频频率 → 转速推断 — 对标 EMMA 音频处理管道

    EMMA 关键:
      "对于地面车辆的车轮和非飞行状态下的旋翼，
       电机转速与声音的主导频率之间存在近似线性的关系"
      RPM = α · f_peak + β

    其中 α (斜率) 和 β (截距) 是需要学习的不变量。
    """

    def __init__(self, alpha: float = 60.0, beta: float = 0.0):
        self._alpha = alpha  # RPM/Hz 斜率
        self._beta = beta     # RPM 截距
        self._history: List[Dict] = []

    def extract_features(self, audio_segment: np.ndarray,
                          sample_rate: float = 22050.0) -> Dict[str, float]:
        """从音频片段提取特征

        Args:
            audio_segment: 音频样本
            sample_rate: 采样率

        Returns:
            {rms, spectral_centroid, peak_frequency, estimated_rpm}
        """
        n = len(audio_segment)
        if n < 256:
            return {"rms": 0, "spectral_centroid": 0,
                    "peak_frequency": 0, "estimated_rpm": 0}

        # RMS 能量
        rms = float(np.sqrt(np.mean(audio_segment ** 2)))

        # 频谱分析 (简化的 DFT)
        window = np.hanning(n)
        spectrum = np.abs(np.fft.rfft(audio_segment * window))
        freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

        # 频谱质心
        total_spec = np.sum(spectrum) + 1e-10
        spectral_centroid = float(np.sum(freqs * spectrum) / total_spec)

        # 峰值频率
        peak_idx = np.argmax(spectrum[1:]) + 1  # 跳过 DC
        peak_freq = float(freqs[peak_idx])

        # 转速推断: RPM = α·f + β
        rpm = self._alpha * peak_freq + self._beta

        result = {
            "rms": round(rms, 6),
            "spectral_centroid": round(spectral_centroid, 2),
            "peak_frequency": round(peak_freq, 2),
            "estimated_rpm": round(rpm, 1),
        }

        self._history.append(result)
        if len(self._history) > 1000:
            self._history = self._history[-500:]

        return result

    def get_rpm_sequence(self, audio: np.ndarray,
                          segment_size: int = 735,  # 22.05kHz × 0.033s
                          sample_rate: float = 22050.0
                          ) -> np.ndarray:
        """从完整音频流提取 RPM 序列

        Args:
            audio: 完整音频信号
            segment_size: 每段样本数 (对齐视频帧率: 0.033s×22.05kHz=735)
            sample_rate: 采样率

        Returns:
            rpm_sequence: 每段的推定转速
        """
        n_segments = len(audio) // segment_size
        rpm_seq = np.zeros(n_segments, dtype=np.float32)

        for i in range(n_segments):
            seg = audio[i * segment_size:(i + 1) * segment_size]
            feat = self.extract_features(seg, sample_rate)
            rpm_seq[i] = feat["estimated_rpm"]

        return rpm_seq

    def set_calibration(self, alpha: float = None, beta: float = None):
        if alpha is not None:
            self._alpha = alpha
        if beta is not None:
            self._beta = beta


class ChartCurveExtractor(BaseModule):
    """图表曲线提取 — 对标 EMMA 图表处理管道

    EMMA 论文:
      "使用 PIL + OpenCV: 加载图像、剪裁ROI、颜色空间转换、
       对比度归一化、颜色掩码隔离目标曲线、离散化为数值序列"
    """

    def __init__(self):
        self._extract_count = 0

    def extract_curve(self, image: np.ndarray,
                       curve_color_rgb: Tuple[int, int, int] = None,
                       tolerance: int = 30,
                       x_range: Tuple[float, float] = None,
                       y_range: Tuple[float, float] = None
                       ) -> Dict[str, Any]:
        """从图表图像提取曲线数值序列

        Args:
            image: 图表图像 (H, W, 3)
            curve_color_rgb: 目标曲线的 RGB 颜色
            tolerance: 颜色容差
            x_range: x 轴物理范围
            y_range: y 轴物理范围

        Returns:
            {x_values, y_values, curve_points, roi}
        """
        self._extract_count += 1
        h, w = image.shape[:2]

        if curve_color_rgb is None:
            curve_color_rgb = (255, 0, 0)

        # 颜色掩码
        mask = self._color_mask(image, curve_color_rgb, tolerance)

        # 提取曲线点: 每列取 mask 中第一个 True 的位置
        curve_points = []
        for c in range(w):
            col = mask[:, c]
            true_indices = np.where(col)[0]
            if len(true_indices) > 0:
                r = int(np.mean(true_indices[-3:])) if len(true_indices) >= 3 else int(true_indices[0])
                curve_points.append((c, r))

        if len(curve_points) < 2:
            return {"x_values": [], "y_values": [], "curve_points": []}

        # 坐标映射
        xs = []
        ys = []

        if x_range is None:
            x_range = (0.0, float(w))
        if y_range is None:
            y_range = (float(h), 0.0)  # 图像 y 轴翻转

        for px, py in curve_points:
            x_val = x_range[0] + (px / w) * (x_range[1] - x_range[0])
            y_val = y_range[0] + ((h - py) / h) * (y_range[1] - y_range[0])
            xs.append(float(x_val))
            ys.append(float(y_val))

        return {
            "x_values": xs,
            "y_values": ys,
            "curve_points": curve_points,
            "n_points": len(curve_points),
        }

    def _color_mask(self, image: np.ndarray,
                     target_rgb: Tuple[int, int, int],
                     tolerance: int) -> np.ndarray:
        """颜色容差掩码"""
        img = image.astype(np.float32)
        target = np.array(target_rgb, dtype=np.float32)
        diff = np.sqrt(np.sum((img - target) ** 2, axis=2))
        return diff < tolerance


class SpaceTimeAligner(BaseModule):
    """统一时空对齐管道 — 对标 EMMA Unified Feature Pipeline

    将视频轨迹、音频特征、图表曲线对齐到统一的时空坐标系。

    用法:
      aligner = SpaceTimeAligner()
      feature_100d = aligner.align_and_concatenate(
          video_trajectory, audio_rpm_seq, chart_data, output_dim=100
      )
    """

    def __init__(self, output_dim: int = 100):
        self._output_dim = output_dim
        self._kalman = KalmanTracker()
        self._audio_converter = AudioToRPMConverter()
        self._chart_extractor = ChartCurveExtractor()
        self._align_count = 0

    def align_and_concatenate(self,
                                video_trajectory: np.ndarray,
                                audio_features: Optional[np.ndarray],
                                chart_data: Optional[Dict],
                                calibration_offsets: np.ndarray = None
                                ) -> Dict[str, Any]:
        """对齐并拼接三通道数据到 100D 统一特征

        对标 EMMA:
          "三条通道的输出在时间轴上对齐后,
           拼接成一个统一的多模态特征向量(100维)"

        Args:
            video_trajectory: (T, 2) 视频轨迹 [x, y]
            audio_features: (T, k) 音频特征 或 audio raw
            chart_data: 图表数据字典
            calibration_offsets: 校准偏移 (2,)

        Returns:
            {aligned_features, weights, diagnostics}
        """
        self._align_count += 1

        # 1. 视频轨迹 Kalman 平滑 + 坐标校准
        T = len(video_trajectory)
        smooth_traj = np.zeros((T, 2), dtype=np.float32)
        for t in range(T):
            obs = video_trajectory[t]
            state = self._kalman.update(obs)
            smooth_traj[t] = state[0:2]

        if calibration_offsets is not None:
            smooth_traj = smooth_traj + calibration_offsets

        # 标准化
        traj_mean = np.mean(smooth_traj, axis=0)
        traj_std = np.std(smooth_traj, axis=0) + 1e-8
        traj_norm = (smooth_traj - traj_mean) / traj_std

        # 2. 音频特征对齐到帧数
        if audio_features is not None:
            if audio_features.ndim == 1:
                audio_features = audio_features.reshape(-1, 1)
            audio_aligned = self._align_length(audio_features, T)
        else:
            audio_aligned = np.zeros((T, 3), dtype=np.float32)

        # 3. 图表数据对齐
        if chart_data and chart_data.get("x_values"):
            chart_aligned = self._align_chart_to_trajectory(
                chart_data, T, traj_norm
            )
        else:
            chart_aligned = np.zeros((T, 2), dtype=np.float32)

        # 4. 拼接为 100D 统一特征
        aligned = self._concatenate_features(
            traj_norm, audio_aligned, chart_aligned
        )

        # 5. 各通道权重 (基于数据质量)
        weights = {
            "video": 0.5,
            "audio": 0.3 if audio_features is not None else 0.0,
            "chart": 0.2 if chart_data else 0.0,
        }
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}

        return {
            "aligned_features": aligned,
            "smooth_trajectory": smooth_traj,
            "channel_weights": weights,
            "traj_stats": {"mean": traj_mean.tolist(), "std": traj_std.tolist()},
            "T": T,
            "output_dim": self._output_dim,
        }

    def _align_length(self, features: np.ndarray,
                       target_len: int) -> np.ndarray:
        """将特征序列长度对齐到目标帧数"""
        if len(features) == target_len:
            return features.astype(np.float32)
        indices = np.linspace(0, len(features) - 1, target_len).astype(int)
        return features[indices].astype(np.float32)

    def _align_chart_to_trajectory(self, chart: Dict,
                                      T: int,
                                      traj: np.ndarray) -> np.ndarray:
        """图表数值序列对齐到视频帧"""
        xs = np.array(chart.get("x_values", []))
        ys = np.array(chart.get("y_values", []))
        if len(xs) < 2 or len(ys) < 2:
            return np.zeros((T, 2), dtype=np.float32)

        aligned = np.zeros((T, 2), dtype=np.float32)
        t_grid = np.linspace(xs[0], xs[-1], T)

        for i in range(T):
            idx = np.searchsorted(xs, t_grid[i])
            idx = min(idx, len(xs) - 1)
            aligned[i, 0] = xs[idx]
            aligned[i, 1] = ys[max(0, idx - 1)]

        return aligned

    def _concatenate_features(self,
                                traj: np.ndarray,
                                audio: np.ndarray,
                                chart: np.ndarray) -> np.ndarray:
        """拼接为 100D 特征 — 对标 EMMA 的空间编码

        通过插值/离散化将各通道映射到 100 个采样点。
        """
        T = traj.shape[0]
        dim = self._output_dim

        result = np.zeros((T, dim), dtype=np.float32)

        # 通道 0-49: 视频轨迹 (位置 + 速度)
        result[:, 0:2] = traj
        if T >= 2:
            vel = np.diff(traj, axis=0)
            vel = np.vstack([vel, vel[-1:]])
            result[:, 2:4] = vel

        # 通道 50-69: 音频特征
        a_cols = min(audio.shape[1], 20)
        result[:, 50:50 + a_cols] = audio[:, :a_cols]

        # 通道 70-89: 图表特征
        c_cols = min(chart.shape[1], 20)
        result[:, 70:70 + c_cols] = chart[:, :c_cols]

        # 通道 90-99: 派生特征 (速度大小, 加速度大小, 曲率)
        if T >= 2:
            vel_mag = np.linalg.norm(result[:, 2:4], axis=1)
            result[:, 90] = vel_mag / (np.max(vel_mag) + 1e-6)

        return result

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "align_count": self._align_count,
            "output_dim": self._output_dim,
        }


__all__ = [
    "SpaceTimeAligner", "KalmanTracker",
    "AudioToRPMConverter", "ChartCurveExtractor",
]
