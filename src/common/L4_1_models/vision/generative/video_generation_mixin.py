# -*- coding: utf-8 -*-
"""视频生成Mixin — 时序3D卷积 + 潜空间VAE + 流匹配latent预测 v1.0

解决当前视觉生成架构的核心问题：
  1. 帧间独立 → 时序3D卷积建模运动
  2. 像素空间计算量大 → VAE潜空间压缩（64×64→8×8，计算量减64倍）
  3. FlowMatching只做状态预测 → 扩展到latent序列预测

架构：
  图像序列 → VAE编码器 → latent序列 → 流匹配预测 → 3D时序卷积 → VAE解码器 → 视频帧

设计原则（P145/P168）：
  - Mixin扩展模式，不创建独立模块
  - 实现TrainableComponent接口
  - 单文件≤500行
  - 配置驱动，无硬编码
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("VideoGenerationMixin")


class VideoGenerationMixin:
    """视频生成Mixin — 时序建模 + 潜空间压缩 + 流匹配视频生成

    扩展VisionGenerationMixin，从"图像生成器"升级为"视频生成器"。
    """

    def _init_video_generation(
        self,
        latent_spatial_size: int = 8,
        latent_channels: int = 16,
        image_size: int = 64,
        image_channels: int = 3,
        temporal_kernel_size: int = 3,
        flow_steps: int = 10,
    ):
        """初始化视频生成组件

        Args:
            latent_spatial_size: 潜空间空间尺寸（默认8×8）
            latent_channels: 潜空间通道数（默认16）
            image_size: 输出图像尺寸
            image_channels: 图像通道数
            temporal_kernel_size: 时序卷积核大小
            flow_steps: 流匹配采样步数
        """
        self._video_latent_size = latent_spatial_size
        self._video_latent_channels = latent_channels
        self._video_image_size = image_size
        self._video_image_channels = image_channels
        self._video_flow_steps = flow_steps

        latent_dim = latent_channels * latent_spatial_size * latent_spatial_size

        # ═══════════════════════════════════════════════════════
        # 1. 潜空间VAE（编码器+解码器）
        # ═══════════════════════════════════════════════════════
        # 编码器: [B,3,64,64] → [B,16,8,8]
        ch = 16
        self.vae_encoder = nn.Sequential(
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
        self.vae_decoder = nn.Sequential(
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

        # ═══════════════════════════════════════════════════════
        # 2. 时序3D卷积（帧间运动建模）
        # ═══════════════════════════════════════════════════════
        # 输入: [B, C, T, H, W]，在时间维度上卷积
        self.temporal_conv = nn.Sequential(
            nn.Conv3d(
                latent_channels, latent_channels,
                kernel_size=(temporal_kernel_size, 3, 3),
                padding=(temporal_kernel_size // 2, 1, 1),
                bias=False,
            ),
            nn.BatchNorm3d(latent_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(
                latent_channels, latent_channels,
                kernel_size=(temporal_kernel_size, 3, 3),
                padding=(temporal_kernel_size // 2, 1, 1),
                bias=False,
            ),
            nn.BatchNorm3d(latent_channels),
            nn.SiLU(inplace=True),
        )

        # ═══════════════════════════════════════════════════════
        # 3. 流匹配latent预测器
        # ═══════════════════════════════════════════════════════
        # 预测latent序列的变化速度 v = dx/dt
        self.flow_time_embed = nn.Sequential(
            nn.Linear(1, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.flow_predictor = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.SiLU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

        # 训练统计
        self._video_train_steps = 0
        self._video_last_loss = 0.0

        logger.info(
            "视频生成Mixin初始化: VAE[%d→%dx%dx%d], 时序3D卷积, 流匹配%d步",
            image_size, latent_channels, latent_spatial_size, latent_spatial_size,
            flow_steps,
        )

    # ═══════════════════════════════════════════════════════════
    # 1. VAE 编解码
    # ═══════════════════════════════════════════════════════════

    def vae_encode(self, images: torch.Tensor) -> torch.Tensor:
        """图像→潜空间编码

        Args:
            images: [B, C, H, W] 图像

        Returns:
            latent: [B, latent_channels, 8, 8] 潜空间特征
        """
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.shape[-1] != self._video_image_size:
            images = F.interpolate(
                images,
                size=(self._video_image_size, self._video_image_size),
                mode="bilinear", align_corners=False,
            )
        return self.vae_encoder(images)

    def vae_decode(self, latents: torch.Tensor) -> torch.Tensor:
        """潜空间→图像解码

        Args:
            latents: [B, latent_channels, 8, 8] 潜空间特征

        Returns:
            images: [B, C, H, W] 重建图像
        """
        return self.vae_decoder(latents)

    def vae_reconstruct(self, images: torch.Tensor) -> torch.Tensor:
        """编码→解码重建"""
        return self.vae_decode(self.vae_encode(images))

    # ═══════════════════════════════════════════════════════════
    # 2. 时序3D卷积
    # ═══════════════════════════════════════════════════════════

    def temporal_smooth_3d(self, latent_sequence: torch.Tensor) -> torch.Tensor:
        """时序3D卷积平滑（建模帧间运动）

        Args:
            latent_sequence: [B, T, C, H, W] latent序列

        Returns:
            smoothed: [B, T, C, H, W] 时序平滑后的序列
        """
        # [B, T, C, H, W] → [B, C, T, H, W]
        x = latent_sequence.permute(0, 2, 1, 3, 4)
        x = self.temporal_conv(x)
        # 残差连接（保留原始信息，只添加运动增量）
        x = x + latent_sequence.permute(0, 2, 1, 3, 4)
        # [B, C, T, H, W] → [B, T, C, H, W]
        return x.permute(0, 2, 1, 3, 4)

    # ═══════════════════════════════════════════════════════════
    # 3. 流匹配latent序列预测
    # ═══════════════════════════════════════════════════════════

    def flow_predict_velocity(
        self, latent: torch.Tensor, t: float,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """流匹配：预测latent变化速度 v = dx/dt

        Args:
            latent: [B, latent_dim] 展平的latent
            t: 时间步 [0,1]
            condition: [B, cond_dim] 条件向量（可选）

        Returns:
            velocity: [B, latent_dim] 变化速度
        """
        t_embed = self.flow_time_embed(
            torch.tensor([[t]], device=latent.device)
        )
        if condition is not None:
            if condition.dim() == 1:
                condition = condition.unsqueeze(0)
            x = torch.cat([latent, condition], dim=-1)
        else:
            x = torch.cat([latent, t_embed.expand(latent.shape[0], -1)], dim=-1)
        return self.flow_predictor(x)

    def flow_generate_sequence(
        self,
        initial_latent: torch.Tensor,
        num_frames: int = 16,
        condition: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """流匹配生成latent序列

        使用Euler积分：x_{t+dt} = x_t + v * dt

        Args:
            initial_latent: [C, H, W] 初始latent
            num_frames: 生成帧数
            condition: 条件向量
            num_steps: 流匹配步数（默认用配置值）

        Returns:
            sequence: [T, C, H, W] latent序列
        """
        steps = num_steps or self._video_flow_steps
        dt = 1.0 / steps

        # 展平初始latent
        latent_flat = initial_latent.flatten().unsqueeze(0)
        sequence = [initial_latent.clone()]

        current = latent_flat.clone()
        for frame_idx in range(1, num_frames):
            # 每帧进行一次流匹配积分
            for step in range(steps):
                t = step * dt
                v = self.flow_predict_velocity(current, t, condition)
                current = current + v * dt
            # 恢复空间形状
            latent_spatial = current.view(
                self._video_latent_channels,
                self._video_latent_size,
                self._video_latent_size,
            )
            sequence.append(latent_spatial.clone())

        return torch.stack(sequence)  # [T, C, H, W]

    # ═══════════════════════════════════════════════════════════
    # 4. 完整视频生成管线
    # ═══════════════════════════════════════════════════════════

    def generate_video(
        self,
        initial_image: Optional[torch.Tensor] = None,
        num_frames: int = 16,
        condition: Optional[torch.Tensor] = None,
        use_temporal_smooth: bool = True,
    ) -> List[torch.Tensor]:
        """完整视频生成：图像→VAE编码→流匹配预测→时序平滑→VAE解码

        Args:
            initial_image: [C,H,W] 初始图像（None则随机初始化）
            num_frames: 生成帧数
            condition: 条件向量
            use_temporal_smooth: 是否启用3D时序平滑

        Returns:
            frames: List[torch.Tensor]，每帧[C,H,W]
        """
        with torch.no_grad():
            # 1. 初始图像编码
            if initial_image is not None:
                if initial_image.dim() == 3:
                    initial_image = initial_image.unsqueeze(0)
                initial_latent = self.vae_encode(initial_image)[0]
            else:
                initial_latent = torch.randn(
                    self._video_latent_channels,
                    self._video_latent_size,
                    self._video_latent_size,
                ) * 0.1

            # 2. 流匹配生成latent序列
            latent_seq = self.flow_generate_sequence(
                initial_latent, num_frames, condition
            )  # [T, C, H, W]

            # 3. 时序3D卷积平滑
            if use_temporal_smooth and num_frames >= 3:
                latent_seq = latent_seq.unsqueeze(0)  # [1, T, C, H, W]
                latent_seq = self.temporal_smooth_3d(latent_seq)
                latent_seq = latent_seq.squeeze(0)  # [T, C, H, W]

            # 4. VAE解码为像素帧
            frames = []
            for i in range(num_frames):
                frame = self.vae_decode(latent_seq[i:i+1])[0]
                frames.append(frame)

        return frames

    # ═══════════════════════════════════════════════════════════
    # 5. 训练接口
    # ═══════════════════════════════════════════════════════════

    def train_video_step(
        self, batch: Dict[str, Any], global_step: int,
    ) -> Dict[str, float]:
        """视频训练单步（VAE重建 + 时序一致性 + 流匹配）

        Args:
            batch: {"images": [B,T,C,H,W] 或 [B,C,H,W]}
            global_step: 全局步数

        Returns:
            metrics: 损失指标
        """
        images = batch.get("images")
        if images is None:
            images = batch.get("video_frames")
        if images is None:
            return {"video_loss": 0.0, "skipped": 1.0}

        # 单帧图像扩展为序列
        if images.dim() == 4:
            images = images.unsqueeze(1).expand(-1, 4, -1, -1, -1)

        B, T, C, H, W = images.shape

        # 1. VAE重建损失
        images_flat = images.view(B * T, C, H, W)
        latents = self.vae_encode(images_flat)
        recon = self.vae_decode(latents)
        vae_loss = F.mse_loss(recon, images_flat)

        # 2. 时序一致性损失（相邻帧latent差异平滑）
        if T >= 2:
            latents_seq = latents.view(B, T, -1)
            temporal_diff = latents_seq[:, 1:] - latents_seq[:, :-1]
            temporal_loss = torch.mean(temporal_diff ** 2) * 0.1
        else:
            temporal_loss = torch.tensor(0.0)

        # 3. 流匹配损失（预测速度的MSE）
        if T >= 2:
            # 用真实帧间差异作为速度目标
            target_velocity = latents_seq[:, 1:] - latents_seq[:, :-1]
            # 简化：用当前latent预测下一帧
            pred_next = self.flow_predict_velocity(
                latents_seq[:, :-1].reshape(-1, latents_seq.shape[-1]),
                t=0.5,
            )
            flow_loss = F.mse_loss(
                pred_next.view(B, T - 1, -1),
                target_velocity,
            ) * 0.5
        else:
            flow_loss = torch.tensor(0.0)

        total_loss = vae_loss + temporal_loss + flow_loss

        self._video_train_steps += 1
        self._video_last_loss = total_loss.item()

        return {
            "video_vae_loss": vae_loss.item(),
            "video_temporal_loss": temporal_loss.item(),
            "video_flow_loss": flow_loss.item(),
            "video_total": total_loss.item(),
            "video_steps": self._video_train_steps,
        }

    def get_video_trainable_params(self) -> List[nn.Parameter]:
        """获取视频生成组件的可训练参数"""
        params = list(self.vae_encoder.parameters())
        params += list(self.vae_decoder.parameters())
        params += list(self.temporal_conv.parameters())
        params += list(self.flow_time_embed.parameters())
        params += list(self.flow_predictor.parameters())
        return params

    def video_status(self) -> Dict[str, Any]:
        """视频生成组件状态报告"""
        latent_size = self._video_latent_channels * self._video_latent_size ** 2
        pixel_size = self._video_image_channels * self._video_image_size ** 2
        compression = pixel_size / latent_size
        return {
            "vae_latent": f"{self._video_latent_channels}x{self._video_latent_size}x{self._video_latent_size}",
            "compression_ratio": f"{compression:.1f}x",
            "temporal_conv": "3D Conv (kernel=3)",
            "flow_matching": f"{self._video_flow_steps} steps Euler",
            "trainable_params": sum(p.numel() for p in self.get_video_trainable_params()),
            "train_steps": self._video_train_steps,
            "last_loss": self._video_last_loss,
            "pipeline": "Image→VAE_Enc→FlowMatch→3D_Temporal→VAE_Dec→Video",
        }
