# -*- coding: utf-8 -*-
"""
通用 VAE 编解码组件（共享层）

从 VisionGenerativeModel/video_generation_mixin 提取的通用 VAE 编解码。
此处"复用"指类/实现复用，不是权重复用：跨独立实例为多份独立权重，
配置层无跨组件权重共享接线（P1055 §4.2）。当前为单消费者惰性实例化，
[P1057] 状态 experimental。

[P380] Vision 组件拆分专项 - 第一步：VAE 下沉共享层
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SharedVAE(nn.Module):
    """通用 VAE 编解码（共享层）

    从 64x64 图像压缩到 8x8 潜空间，再解码回来。

    架构：
        编码器: [B, 3, 64, 64] → [B, latent_channels, 8, 8]
        解码器: [B, latent_channels, 8, 8] → [B, 3, 64, 64]

    用法：
        vae = SharedVAE(latent_channels=16, image_channels=3)
        latent = vae.encode(images)
        recon = vae.decode(latent)
    """

    def __init__(
        self,
        image_channels: int = 3,
        latent_channels: int = 16,
        base_channels: int = 16,
        image_size: int = 64,
    ):
        super().__init__()
        self.image_channels = image_channels
        self.latent_channels = latent_channels
        self.image_size = image_size

        ch = base_channels

        # 编码器: [B, 3, 64, 64] → [B, 16, 8, 8]
        self.encoder = nn.Sequential(
            # [3,64,64] → [16,32,32]
            nn.Conv2d(image_channels, ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),
            # [16,32,32] → [32,16,16]
            nn.Conv2d(ch, ch * 2, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch * 2),
            nn.SiLU(inplace=True),
            # [32,16,16] → [16,8,8]
            nn.Conv2d(ch * 2, latent_channels, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.Tanh(),  # 归一化到[-1,1]
        )

        # 解码器: [B,16,8,8] → [B,3,64,64]
        self.decoder = nn.Sequential(
            # [16,8,8] → [32,16,16]
            nn.ConvTranspose2d(latent_channels, ch * 2, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch * 2),
            nn.SiLU(inplace=True),
            # [32,16,16] → [16,32,32]
            nn.ConvTranspose2d(ch * 2, ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),
            # [16,32,32] → [3,64,64]
            nn.ConvTranspose2d(ch, image_channels, 4, stride=2, padding=1, bias=True),
            nn.Sigmoid(),
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """图像 → 潜空间编码

        Args:
            images: [B, C, H, W] 图像

        Returns:
            latent: [B, latent_channels, 8, 8] 潜空间特征
        """
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.shape[-1] != self.image_size:
            images = F.interpolate(
                images,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return self.encoder(images)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """潜空间 → 图像解码

        Args:
            latents: [B, latent_channels, 8, 8] 潜空间特征

        Returns:
            images: [B, C, H, W] 重建图像
        """
        return self.decoder(latents)

    def reconstruct(self, images: torch.Tensor) -> torch.Tensor:
        """编码→解码重建"""
        return self.decode(self.encode(images))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """前向：重建"""
        return self.reconstruct(images)
