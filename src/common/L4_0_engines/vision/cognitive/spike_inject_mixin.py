# -*- coding: utf-8 -*-
"""SpikeInjectMixin — 特征→脉冲编码→突触滤波→注入认知矩阵

仿生通信层（区域间通信协议，对应神经元发放/轴突传递）：

    区域内连续计算（VisionEncoderL425 + Omni 融合）
        → 速率编码（发放率编码信息）
        → α 突触滤波（PSC 电流）
        → 认知意识矩阵注入（M' = α·M + (1-α)·w·I_vis）

设计说明（P286 修正 2026-09-13）：
  "传递到认知意识矩阵"应走脉冲载体——神经元区域间通信是脉冲序列，
  不是连续特征直喂。Transformer 只负责区域内特征整合（皮层柱内计算），
  区域→矩阵的通信层恢复脉冲仿生。

实现要点：
  - 速率编码确定性（固定种子 + 独立 Generator），推理可复现
  - α 突触滤波用因果卷积（kernel = t/τ·exp(-t/τ)），不泄漏未来
  - 时间聚合（mean）得注入电流向量，适配矩阵 visual_feat 通道
"""
from __future__ import annotations

from typing import Any

import numpy as np


class SpikeInjectMixin:
    """脉冲注入 Mixin（ClosedLoopVisualLearn 组合，不独立成模块）"""

    def _rate_encode(
        self, feat: Any, n_steps: int = 8, max_rate: float = 1.0,
        seed: int = 0,
    ) -> Any:
        """速率编码：归一化特征 → 发放概率 → 脉冲序列 (n_steps, feat_dim)

        P(spike=1) = value × max_rate（Poisson 速率编码）
        """
        import torch
        f = torch.as_tensor(feat, dtype=torch.float32).clamp(0.0, 1.0)
        probs = f * max_rate
        # [P404] 从DeviceAdapter读generator！不要自己创建！
        from common.L2_0_tools.device.device_adapter import DeviceAdapter
        g = DeviceAdapter.get_instance().get_generator(seed=seed)
        spikes = (
            torch.rand(n_steps, probs.numel(), generator=g) < probs.repeat(n_steps, 1)
        ).float()
        return spikes

    def _alpha_synaptic(self, spikes: Any, tau: float = 2.0) -> Any:
        """α 函数突触滤波：I(t) = Σ_{t'≤t} spike(t')·(t−t')/τ·exp(−(t−t')/τ)

        因果卷积实现（不泄漏未来时刻），返回 (n_steps, feat_dim) 电流
        """
        import torch
        from torch.nn.functional import conv1d
        n = int(spikes.shape[0])
        t = torch.arange(n, dtype=torch.float32)
        kernel = (t / tau) * torch.exp(-t / tau)
        x = spikes.transpose(0, 1).unsqueeze(1)      # (feat, 1, steps)
        k = kernel.flip(0).view(1, 1, n)              # 因果核
        out = conv1d(x, k, padding=n - 1)[..., :n]    # 因果卷积
        return out.squeeze(1).transpose(0, 1)         # (steps, feat)

    def _spike_inject(self, fused: Any, seed: int = 0) -> np.ndarray:
        """仿生通信层：融合特征 → 速率脉冲 → 突触电流 → 聚合注入向量

        Args:
            fused: Omni 融合输出（可 detach 的张量）
            seed: 速率编码随机种子（按帧递增，帧内确定性）

        Returns:
            注入电流向量 (feat_dim,) float32
        """
        feat = fused.detach().cpu().numpy().ravel().astype(np.float32)
        fmin, fmax = float(np.min(feat)), float(np.max(feat))
        if fmax - fmin > 1e-8:
            feat = (feat - fmin) / (fmax - fmin)
        spikes = self._rate_encode(feat, seed=seed)
        current = self._alpha_synaptic(spikes)
        return current.mean(dim=0).numpy().astype(np.float32)

    def _spike_sequence(
        self, fused: Any, n_steps: int = 4, seed: int = 0,
    ) -> np.ndarray:
        """仿生通信层（时间保留）：融合特征 → 速率脉冲 → 突触电流序列

        与 _spike_inject 的区别：不聚合时间维，返回 (n_steps, feat_dim)
        电流序列——保留突触电流的累积/衰减时间动态，供矩阵按时间步
        对齐注入（P286 §5.7，对齐 _state_param 的 time_steps 维）。

        Args:
            fused: Omni 融合输出（可 detach 的张量）
            n_steps: 序列长度（建议对齐矩阵 time_steps）
            seed: 速率编码随机种子

        Returns:
            突触电流序列 (n_steps, feat_dim) float32
        """
        feat = fused.detach().cpu().numpy().ravel().astype(np.float32)
        fmin, fmax = float(np.min(feat)), float(np.max(feat))
        if fmax - fmin > 1e-8:
            feat = (feat - fmin) / (fmax - fmin)
        spikes = self._rate_encode(feat, n_steps=n_steps, seed=seed)
        current = self._alpha_synaptic(spikes)
        return current.numpy().astype(np.float32)
