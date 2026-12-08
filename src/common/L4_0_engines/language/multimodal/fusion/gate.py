# -*- coding: utf-8 -*-
"""
多模态注意力门控融合 — 替代硬编码 5 通道 Z-score 拼接
=======================================================

问题：
  现有融合（PhysicalDataTrainer.capture_sensory+PerceptionBridge）：
    5 通道各取 64D → Z-score 归一化 → np.concatenate → 截断 256D
  问题：
    1. 硬编码通道权重均等 (每个通道固定 64D)
    2. 无注意力门控 — 低质量通道同等对待
    3. 归一化策略简陋 (全局 Z-score，非滑动窗口)

方案：
  可学习注意力门控 — 每个通道输出自己权重，动态调节融合。
  通道质量自动评估 → 低质量通道降权或关闭。

用法:
  gate = MultimodalFusionGate(dim_per_channel=64, num_channels=5)
  fused = gate.forward(channels)
  # channels: Dict[str, np.ndarray]  或  Dict[str, SensoryFrame]
"""


from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.language.fusion_gate_types import ChannelQuality

logger = logging.getLogger(__name__)


class MultimodalFusionGate:
    """可学习多模态注意力门控融合

    每个通道 (camera/audio/touch/screen/imu) 动态学习注意力权重。
    低质量通道自动降权或关闭，高质量通道权重放大。

    用法:
      gate = MultimodalFusionGate(num_channels=5, dim_per_channel=64)

      channels = {
          "camera": camera_feature_64d,
          "audio": audio_feature_64d,
          "touch": touch_feature_64d,
          "screen": screen_feature_64d,
          "imu": imu_feature_64d,
      }
      fused_256d, quality = gate.forward(channels)
    """

    def __init__(self, num_channels: int = 5, dim_per_channel: int = 64,
                 output_dim: int = 256):
        self._num_channels = num_channels
        self._dim_per_channel = dim_per_channel
        self._output_dim = output_dim
        self._channel_order: List[str] = []

        # 可学习注意力权重 (EMA 平滑)
        self._weights = np.ones(num_channels, dtype=np.float32) / num_channels
        self._weight_ema = np.ones(num_channels, dtype=np.float32) / num_channels

        # 通道质量追踪
        self._quality: Dict[str, ChannelQuality] = OrderedDict()

        # SNR 历史 (滑动窗口)
        self._snr_window: Dict[str, list] = {}
        self._snr_window_size = 32

        # EMA 参数
        self._ema_beta = 0.9

        # 质量阈值
        self._min_active_weight = 0.05
        self._max_consecutive_failures = 8

        # 统计
        self._fuse_count = 0
        self._total_quality_loss = 0.0

    def set_channels(self, names: List[str]):
        """设置通道名称（首次使用前调用）"""
        self._channel_order = list(names)
        self._num_channels = len(names)
        self._weights = np.ones(len(names), dtype=np.float32) / len(names)
        self._weight_ema = self._weights.copy()
        for name in names:
            if name not in self._quality:
                self._quality[name] = ChannelQuality(name=name)
            if name not in self._snr_window:
                self._snr_window[name] = []

    def forward(self, channels: Dict[str, Optional[np.ndarray]],
                ) -> Tuple[np.ndarray, Dict[str, ChannelQuality]]:
        """前向融合 — 注意力门控 + 质量评估

        Args:
            channels: {channel_name: feature_vector} (每个都是 dim_per_channel 维)

        Returns:
            fused: 输出融合向量 (output_dim 维)
            quality: 每个通道的质量报告
        """
        self._fuse_count += 1

        # 确保通道已初始化
        active_channels = [k for k, v in channels.items() if v is not None]
        if not self._channel_order:
            self.set_channels(active_channels or ["camera", "audio", "touch", "screen", "imu"])

        # 构建输入矩阵
        input_vecs = []
        active_names = []
        for name in self._channel_order:
            feat = channels.get(name)
            q = self._quality.get(name)
            if q is None:
                q = ChannelQuality(name=name)
                self._quality[name] = q

            if feat is None:
                # 缺失的通道用零填充（降权）
                input_vecs.append(np.zeros(self._dim_per_channel, dtype=np.float32))
                q.consecutive_failures += 1
                if q.consecutive_failures >= self._max_consecutive_failures:
                    q.is_active = False
            else:
                feat = np.asarray(feat, dtype=np.float32)
                if feat.size >= self._dim_per_channel:
                    feat = feat[:self._dim_per_channel]
                else:
                    feat = np.pad(feat, (0, self._dim_per_channel - feat.size))

                # 局部归一化
                s = np.std(feat) + 1e-8
                feat = (feat - np.mean(feat)) / s

                input_vecs.append(feat)
                active_names.append(name)

                # SNR 估计
                snr = self._estimate_snr(feat, name)
                self._snr_window.setdefault(name, []).append(snr)
                if len(self._snr_window[name]) > self._snr_window_size:
                    self._snr_window[name] = self._snr_window[name][-self._snr_window_size:]

                q.recent_snr = snr
                q.last_update = time.time()
                q.consecutive_failures = 0
                q.is_active = True

        # 堆叠输入
        input_stack = np.stack(input_vecs, axis=0)  # (num_channels, dim)

        # 注意力门控
        weights = self._compute_attention_weights(input_stack)

        # 加权融合
        expanded_weights = weights[:, np.newaxis]
        fused = np.sum(input_stack * expanded_weights, axis=0)

        # 分配权重回活性通道
        for i, name in enumerate(self._channel_order):
            if name in self._quality:
                self._quality[name].attention_weight = float(weights[i])

        # EMA 平滑
        self._weight_ema = (
            self._ema_beta * self._weight_ema
            + (1 - self._ema_beta) * weights
        )

        # 扩展到 output_dim
        if fused.size < self._output_dim:
            fused = np.pad(fused, (0, self._output_dim - fused.size))
        else:
            fused = fused[:self._output_dim]

        # 最终归一化
        fused_norm = np.linalg.norm(fused) + 1e-8
        fused = fused / fused_norm

        return fused.astype(np.float32), dict(self._quality)

    def _compute_attention_weights(self, input_stack: np.ndarray) -> np.ndarray:
        """计算每个通道的注意力权重

        三个因素:
          1. 通道能量 (信号强度) — 高能量=高质量
          2. 通道独特性 (与其他通道的相似度越低越独特 → 权重↑)
          3. 历史 SNR (滑动窗口平均)
        """
        n_ch = input_stack.shape[0]
        weights = np.ones(n_ch, dtype=np.float32) / n_ch

        # 因子 1: 通道能量
        channel_energy = np.linalg.norm(input_stack, axis=1) + 1e-8
        energy_weights = channel_energy / np.sum(channel_energy)

        # 因子 2: 独特性（与平均向量的距离）
        mean_vec = np.mean(input_stack, axis=0)
        uniqueness = np.array([
            np.linalg.norm(input_stack[i] - mean_vec)
            for i in range(n_ch)
        ]) + 1e-8
        uniqueness_weights = uniqueness / np.sum(uniqueness)

        # 因子 3: 历史 SNR
        snr_weights = np.ones(n_ch, dtype=np.float32)
        for i, name in enumerate(self._channel_order):
            window = self._snr_window.get(name, [0.5])
            snr_weights[i] = float(np.mean(window[-8:])) if window else 0.5

        # 合成: 能量 0.4 + 独特性 0.3 + SNR 0.3
        weights = (
            energy_weights * 0.4
            + uniqueness_weights * 0.3
            + snr_weights / np.sum(snr_weights + 1e-8) * 0.3
        )

        # 保障最小活性权重
        weights = np.maximum(weights, self._min_active_weight)
        weights = weights / np.sum(weights)

        return weights.astype(np.float32)

    def _estimate_snr(self, feat: np.ndarray, name: str) -> float:
        """估计信号质量 (近似的 SNR)"""
        window = self._snr_window.get(name, [])
        if not window:
            return 1.0

        signal_power = float(np.var(feat) + 1e-8)
        noise_power = float(np.var(np.diff(feat)) / 2.0 + 1e-8)
        snr = signal_power / noise_power

        # 限制在合理范围
        return float(np.clip(snr, 0.01, 100.0))

    def get_channel_mask(self) -> Dict[str, bool]:
        """获取哪些通道是活跃的"""
        return {
            name: q.is_active
            for name, q in self._quality.items()
        }

    def get_weights(self) -> Dict[str, float]:
        return {
            name: float(self._weight_ema[i])
            for i, name in enumerate(self._channel_order)
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "fuse_count": self._fuse_count,
            "channel_weights": self.get_weights(),
            "channel_masks": self.get_channel_mask(),
            "quality_loss": round(self._total_quality_loss, 4),
            "snr": {
                name: round(float(np.mean(self._snr_window.get(name, [0]))), 3)
                for name in self._channel_order
            },
        }


__all__ = ["MultimodalFusionGate", "ChannelQuality"]
