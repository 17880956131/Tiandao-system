# -*- coding: utf-8 -*-
"""
神经渲染器 (True PyTorch可微版) — Neural Renderer

从传统 cv2 双边滤波 → 可训练 CNN 残差细化
- 输入: (warped_frame, original_frame, flow) tensor
- 内部: nn.Conv2d 残差块 + 可学习 refinement_strength
- 输出: 精炼后的 frame
- 真正支持 .backward() 反向传播

修复历史:
  - 2026-07-23: 改造为 nn.Module，替换 cv2.bilateralFilter 为 ResidualRefiner
"""
from __future__ import annotations
import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.types.vision.frame.visual_frame import QualityLevel

logger = logging.getLogger("NeuralRenderer")


class ResidualRefiner(nn.Module):
    """残差细化块 — 替换 cv2.bilateralFilter"""

    def __init__(self, channels: int = 3, hidden: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden, channels, 3, padding=1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.act(self.conv1(x))
        h = self.act(self.conv2(h))
        h = self.conv3(h)
        return residual + h  # 残差连接


class NeuralRenderer(nn.Module):
    """神经渲染器 (可训练) — 帧插值 + 可学习残差细化"""

    # 兼容旧的 _refinement_strength 取值
    _QUALITY_HIDDEN = {
        QualityLevel.FAST: 8,
        QualityLevel.BALANCED: 16,
        QualityLevel.HIGH: 32,
    }

    def __init__(self,
                 quality: QualityLevel = QualityLevel.BALANCED,
                 in_channels: int = 3):
        super().__init__()
        self.quality = quality
        hidden = self._QUALITY_HIDDEN.get(quality, 16)
        self.in_channels = in_channels

        # 可学习 refinement 强度 (替换原 hard-coded 0.3/0.5/0.8)
        self.refinement_logit = nn.Parameter(
            torch.tensor(0.0)  # sigmoid(0) = 0.5
        )

        # 真正的可训练 CNN
        self.refiner = ResidualRefiner(channels=in_channels, hidden=hidden)

        # 可学习的 warp 强度 (替换硬编码 cv2.remap)
        self.warp_alpha = nn.Parameter(torch.tensor(1.0))

    @property
    def refinement_strength(self) -> torch.Tensor:
        with torch.no_grad():
            return torch.sigmoid(self.refinement_logit)

    def warp_frame(self, frame: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """使用光流扭曲帧 (可微 grid_sample 实现)

        Args:
            frame: (B, C, H, W)
            flow: (B, 2, H, W) — dx, dy
        """
        B, C, H, W = frame.shape
        # 构造归一化坐标网格
        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, H, device=frame.device, dtype=frame.dtype),
            torch.linspace(-1, 1, W, device=frame.device, dtype=frame.dtype),
            indexing='ij'
        )
        grid = torch.stack([xs, ys], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)

        # flow 归一化到 [-1, 1]
        flow_norm = flow.clone()
        flow_norm[:, 0] = flow[:, 0] / (W / 2.0) * 2.0
        flow_norm[:, 1] = flow[:, 1] / (H / 2.0) * 2.0
        flow_norm = flow_norm.permute(0, 2, 3, 1)

        warped = F.grid_sample(
            frame,
            (grid + flow_norm * self.warp_alpha).clamp(-1, 1),
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        return warped

    def refine_frame(self, warped: torch.Tensor,
                     original: Optional[torch.Tensor] = None) -> torch.Tensor:
        """优化帧质量 — 用可训练 CNN 残差细化"""
        refined = self.refiner(warped)
        # 残差细化强度 (可学习)
        alpha = torch.sigmoid(self.refinement_logit)
        return warped * (1.0 - alpha) + refined * alpha

    def forward(self, frame: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """渲染下一帧

        Args:
            frame: (B, C, H, W)
            flow: (B, 2, H, W)
        Returns:
            refined: (B, C, H, W)
        """
        warped = self.warp_frame(frame, flow)
        refined = self.refine_frame(warped, frame)
        return refined

    # === 兼容旧 API (numpy 输入) ===
    def render(self, frame, flow):
        """兼容旧 API — numpy 或 torch 输入"""
        if not isinstance(frame, torch.Tensor):
            frame_t = torch.from_numpy(frame).float().permute(2, 0, 1).unsqueeze(0)
        else:
            frame_t = frame
        if not isinstance(flow, torch.Tensor):
            flow_t = torch.from_numpy(flow).float().permute(2, 0, 1).unsqueeze(0)
        else:
            flow_t = flow
        out = self.forward(frame_t, flow_t)
        if not isinstance(frame, torch.Tensor):
            return out.squeeze(0).permute(1, 2, 0).detach().numpy()
        return out

    def warp_frame_np(self, frame_np, flow_np) -> np.ndarray:
        """兼容旧 API — numpy 输入"""
        result = self.render(frame_np, flow_np)
        return result if isinstance(result, np.ndarray) else result.detach().numpy()

    def refine_frame_np(self, warped_np, original_np=None) -> np.ndarray:
        """兼容旧 API — numpy 输入"""
        if not isinstance(warped_np, torch.Tensor):
            warped_t = torch.from_numpy(warped_np).float().permute(2, 0, 1).unsqueeze(0)
        else:
            warped_t = warped_np
        out = self.refine_frame(warped_t)
        if not isinstance(warped_np, torch.Tensor):
            return out.squeeze(0).permute(1, 2, 0).detach().numpy()
        return out


import numpy as np  # noqa: E402
