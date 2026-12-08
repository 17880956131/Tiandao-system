# -*- coding: utf-8 -*-
"""P302: 视觉定位Mixin — 深度预测/视差/3D点图头
从零训练，自监督（多视图光度一致性），不引入第三方权重
"""
from __future__ import annotations
import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("VisionLocalizationMixin")


class VisionLocalizationMixin:
    """视觉定位头Mixin — 从共享编码器特征预测深度/视差

    架构：编码器特征 → 3层卷积上采样 → 深度图 + 置信图
    自监督信号：多视图光度一致性（3个摄像头天然提供）
    """

    def _init_localization_head(
        self,
        encoder_channels: int = 64,
        image_size: int = 64,
        localization_enabled: bool = True,
    ):
        """初始化视觉定位头

        Args:
            encoder_channels: 编码器输出通道数
            image_size: 输出深度图尺寸
            localization_enabled: 是否启用定位头
        """
        self._localization_enabled = localization_enabled
        if not localization_enabled:
            logger.info("[P302] 视觉定位头未启用")
            return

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

        self._localization_image_size = image_size
        logger.info(
            "[P302] 视觉定位头初始化: channels=%d, size=%d",
            encoder_channels, image_size,
        )

    def predict_depth(
        self, encoder_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """从编码器特征预测深度图和置信度

        Args:
            encoder_features: 编码器特征 (B, C, H, W)

        Returns:
            depth: 深度图 (B, 1, H*4, W*4) 经过上采样
            confidence: 置信度图 (B, 1, H, W)
        """
        if not getattr(self, "_localization_enabled", False):
            B = encoder_features.shape[0]
            device = encoder_features.device
            return (
                torch.ones(B, 1, self._localization_image_size, self._localization_image_size, device=device),
                torch.zeros(B, 1, encoder_features.shape[2], encoder_features.shape[3], device=device),
            )

        depth = self.depth_head(encoder_features)  # (B, 1, H*4, W*4)
        confidence = self.confidence_head(encoder_features)  # (B, 1, H, W)
        return depth, confidence

    def compute_depth_loss(
        self,
        depth: torch.Tensor,
        confidence: torch.Tensor,
        image_left: torch.Tensor,
        image_right: torch.Tensor,
        baseline: float = 0.1,
    ) -> Dict[str, torch.Tensor]:
        """计算深度自监督损失（多视图光度一致性）

        Args:
            depth: 预测深度图 (B, 1, H, W)
            confidence: 置信度图 (B, 1, H', W')
            image_left: 左视图图像 (B, 3, H, W)
            image_right: 右视图图像 (B, 3, H, W)
            baseline: 相机基线（用于视差计算）

        Returns:
            loss_dict: 包含photometric_loss, smoothness_loss, total_loss
        """
        if not getattr(self, "_localization_enabled", False):
            return {"total_loss": torch.tensor(0.0, device=depth.device)}

        try:
            # 将深度图上采样到与图像相同尺寸
            if depth.shape[2:] != image_left.shape[2:]:
                depth = F.interpolate(
                    depth, size=image_left.shape[2:],
                    mode="bilinear", align_corners=False,
                )
            # 1. 光度一致性损失：用深度将左视图重投影到右视图
            # 简化版：视差 = baseline / depth，用视差平移左图像
            disparity = baseline / (depth + 1e-6)  # (B, 1, H, W)
            disparity = disparity.clamp(0, 10)

            # 生成采样网格（水平平移）
            B, _, H, W = depth.shape
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(-1, 1, H, device=depth.device),
                torch.linspace(-1, 1, W, device=depth.device),
                indexing="ij",
            )
            grid_x = grid_x.unsqueeze(0).unsqueeze(0) - disparity * 0.1  # 水平偏移
            grid_y = grid_y.unsqueeze(0).unsqueeze(0).expand(B, -1, -1, -1)
            grid = torch.cat([grid_x, grid_y], dim=1).permute(0, 2, 3, 1)  # (B, H, W, 2)

            # 重投影左图像
            image_reprojected = F.grid_sample(
                image_left, grid, mode="bilinear", padding_mode="border", align_corners=True
            )

            # 光度误差
            photometric_error = (image_reprojected - image_right).abs()
            photometric_loss = (photometric_error * confidence.mean(dim=[2, 3], keepdim=True)).mean()

            # 2. 深度平滑性损失（相邻像素深度差异小）
            depth_dx = (depth[:, :, :, 1:] - depth[:, :, :, :-1]).abs().mean()
            depth_dy = (depth[:, :, 1:, :] - depth[:, :, :-1, :]).abs().mean()
            smoothness_loss = depth_dx + depth_dy

            total_loss = photometric_loss + 0.1 * smoothness_loss

            return {
                "photometric_loss": photometric_loss,
                "smoothness_loss": smoothness_loss,
                "total_loss": total_loss,
            }
        except Exception as e:
            logger.warning("[P302] 深度损失计算失败: %s", e)
            return {"total_loss": torch.tensor(0.0, device=depth.device)}

    def get_localization_params(self) -> list:
        """获取定位头可训练参数"""
        if not getattr(self, "_localization_enabled", False):
            return []
        return list(self.depth_head.parameters()) + list(self.confidence_head.parameters())
