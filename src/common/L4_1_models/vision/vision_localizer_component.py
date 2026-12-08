# -*- coding: utf-8 -*-
"""
视觉定位组件（独立）

从 VisionLocalizationMixin 提取的独立视觉定位组件。
输入：编码器特征或图像
输出：深度图 + 置信度图
自监督：多视图光度一致性

[P380] Vision 组件拆分专项 - 第二步：视觉定位独立组件
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Tuple

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult


class VisionLocalizerComponent(BaseTrainableComponent):
    """视觉定位组件 - 从图像特征预测深度/视差

    架构：图像 → VAE编码器 → 深度预测头 → 深度图 + 置信度图

    自监督信号：多视图光度一致性
    """

    def __init__(
        self,
        input_dim: int = 128,
        encoder_channels: int = 64,
        image_size: int = 64,
        baseline: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.encoder_channels = encoder_channels
        self.image_size = image_size
        self.baseline = baseline

        # 输入投影：从特征向量到卷积特征图
        # (B, input_dim) → (B, encoder_channels, H/8, W/8)
        self.input_proj = nn.Linear(input_dim, encoder_channels * 8 * 8)

        # 深度预测头：编码器特征 → 深度图
        self.depth_head = nn.Sequential(
            nn.Conv2d(encoder_channels, encoder_channels // 2, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(encoder_channels // 2, encoder_channels // 4, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(encoder_channels // 4, 1, 3, padding=1),
            nn.Softplus(),  # 深度为正
        )

        # 置信度预测头
        self.confidence_head = nn.Sequential(
            nn.Conv2d(encoder_channels, encoder_channels // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(encoder_channels // 2, 1, 3, padding=1),
            nn.Sigmoid(),  # 置信度0-1
        )

    def get_component_name(self) -> str:
        return "vision_localizer"

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向：预测深度和置信度

        Args:
            x: 输入特征 (B, input_dim)

        Returns:
            depth: 深度图 (B, 1, image_size, image_size)
            confidence: 置信度图 (B, 1, image_size//4, image_size//4)
        """
        B = x.shape[0]

        # 特征向量 → 特征图
        feat = self.input_proj(x)
        feat = feat.view(B, self.encoder_channels, 8, 8)

        # 预测深度和置信度
        depth = self.depth_head(feat)
        confidence = self.confidence_head(feat)

        return depth, confidence

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """单步训练

        Args:
            batch: {"visual_features": (B, input_dim), ...}
            global_step: 全局步数

        Returns:
            TrainStepResult
        """
        # 获取输入
        x = batch.get("visual_features")
        if x is None:
            x = batch.get("state")
        if x is None:
            # 没有输入，返回零loss
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"loss": 0.0},
                auxiliary_losses={},
            )

        # 前向
        depth, confidence = self.forward(x)

        # 自监督损失：鼓励深度图平滑（相邻像素深度差异小）
        depth_dx = (depth[:, :, :, 1:] - depth[:, :, :, :-1]).abs().mean()
        depth_dy = (depth[:, :, 1:, :] - depth[:, :, :-1, :]).abs().mean()
        smoothness_loss = depth_dx + depth_dy

        # 置信度正则：鼓励置信度不要全是1
        confidence_reg = (confidence - 0.5).pow(2).mean()

        # 总损失
        loss = smoothness_loss + 0.1 * confidence_reg

        return TrainStepResult(
            loss=loss,
            metrics={
                "depth_smoothness": smoothness_loss.item(),
                "confidence_reg": confidence_reg.item(),
            },
            auxiliary_losses={},
        )
