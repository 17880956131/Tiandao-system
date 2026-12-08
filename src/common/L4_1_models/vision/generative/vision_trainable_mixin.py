# -*- coding: utf-8 -*-
"""视觉训练Mixin — TrainableComponent接口 + 编码器对接 v1.0

为VisionGenerationMixin添加：
  1. TrainableComponent接口（接入WholeBrainTrainingEngine）
  2. GenerativeVisionEncoder编码器对接（形成编码-解码自监督闭环）
  3. 真实摄像头数据训练支持

设计原则（P145/P168）：
  - Mixin扩展模式，不创建独立模块
  - 实现TrainableComponent协议，由WholeBrainTrainingEngine统一调度
  - 禁止独立Trainer/优化器/训练循环
  - 单文件≤500行

用法：
  class VisionWorldModel(FlowMatchingPredictor, VisionGenerationMixin, VisionTrainableMixin):
      pass

  # 注册到ComponentRegistry
  registry = ComponentRegistry.get_instance()
  registry.register(model)

  # WholeBrainTrainingEngine自动调度训练
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("VisionTrainableMixin")


class VisionTrainableMixin:
    """视觉训练Mixin — TrainableComponent接口 + 编码器对接

    扩展VisionGenerationMixin，使其：
      1. 实现TrainableComponent协议，接入全脑联合训练
      2. 对接GenerativeVisionEncoder编码器，形成真正的自监督闭环
      3. 支持真实摄像头/屏幕数据作为训练输入
    """

    def _init_vision_trainable(
        self,
        use_pretrained_encoder: bool = False,
        encoder_latent_dim: int = 64,
        encoder_image_size: int = 64,
    ):
        """初始化视觉训练组件

        Args:
            use_pretrained_encoder: 是否使用GenerativeVisionEncoder的预训练编码器
            encoder_latent_dim: 编码器潜空间维度
            encoder_image_size: 编码器输入图像尺寸
        """
        self._use_vision_encoder = use_pretrained_encoder
        self._vision_encoder = None

        if use_pretrained_encoder:
            try:
                from common.L4_1_models.vision.generative.vision.encoder import (
                    ConvEncoder,
                )
                self._vision_encoder = ConvEncoder(
                    latent_dim=encoder_latent_dim,
                    image_size=encoder_image_size,
                )
                logger.info("视觉编码器已加载: ConvEncoder(latent_dim=%d)", encoder_latent_dim)
            except Exception as e:
                logger.warning("视觉编码器加载失败，使用随机潜空间: %s", e)
                self._vision_encoder = None

        # 训练统计
        self._vision_total_steps = 0
        self._vision_loss_history = []

    # ═══════════════════════════════════════════════════════════
    # 1. TrainableComponent 接口实现
    # ═══════════════════════════════════════════════════════════

    def get_component_name(self) -> str:
        """组件名称（TrainableComponent接口）"""
        return "vision_generation"

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数（TrainableComponent接口）

        包含：状态投影层 + 像素解码器 + 时序平滑层 + 编码器（如启用）
        """
        params = list(self.state_to_vision_proj.parameters())
        params += list(self.vision_decoder_fc.parameters())
        params += list(self.vision_decoder_conv.parameters())
        params += list(self.temporal_smoother.parameters())
        if self._vision_encoder is not None:
            params += list(self._vision_encoder.parameters())
        return params

    def get_default_train_config(self):
        """获取默认训练配置（TrainableComponent接口）"""
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentTrainConfig,
        )
        return ComponentTrainConfig(
            name="vision_generation",
            enabled=True,
            learning_rate=1e-3,
            weight_decay=0.01,
            freeze=False,
            grad_clip=1.0,
            loss_weight=0.5,
            train_every_n_steps=2,  # 每2步训练一次（视觉训练较耗时）
        )

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置（Mixin安全实现）"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception as e:
                logger.warning("get_train_config 执行失败: %s", e)
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self) -> bool:
        """检查组件是否可训练（兼容ComponentRegistry）"""
        config = self.get_default_train_config()
        return config.enabled and not config.freeze and len(self.get_trainable_params()) > 0

    def freeze(self):
        """冻结组件参数"""
        for p in self.get_trainable_params():
            p.requires_grad = False

    def unfreeze(self):
        """解冻组件参数"""
        for p in self.get_trainable_params():
            p.requires_grad = True

    def train_step(
        self, batch: Dict[str, Any], global_step: int
    ):
        """执行单步训练（TrainableComponent接口）

        由WholeBrainTrainingEngine调用，不自带优化器/训练循环。

        Args:
            batch: 训练数据批次，支持以下key：
                - "images": [B,C,H,W] 图像张量（优先）
                - "vision_images": 同上
                - "states": [B,state_dim] 状态向量（用于状态→图像训练）
            global_step: 全局训练步数

        Returns:
            TrainStepResult: 包含损失和指标
        """
        from common.L3_0_base.base.trainer.trainable_component import (
            TrainStepResult,
        )

        # 获取训练图像
        images = batch.get("images")
        if images is None:
            images = batch.get("vision_images")
        if images is None:
            # 如果没有图像，用状态生成图像做自监督
            states = batch.get("states")
            if states is not None:
                with torch.no_grad():
                    latents = self.state_to_vision_latent(states)
                    images = self.latent_to_pixels(latents).detach()
            else:
                # 无数据时返回零损失
                return TrainStepResult(
                    loss=torch.tensor(0.0, requires_grad=True),
                    metrics={"vision_loss": 0.0, "skipped": 1.0},
                )

        # 确保图像尺寸和通道正确
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.shape[1] != self._vision_channels:
            images = images[:, :self._vision_channels, :, :]
        if images.shape[-1] != self._vision_image_size:
            images = F.interpolate(
                images,
                size=(self._vision_image_size, self._vision_image_size),
                mode="bilinear",
                align_corners=False,
            )

        # 编码-解码闭环
        if self._vision_encoder is not None:
            # 使用真实编码器：图像→潜空间→重建图像
            latents = self._vision_encoder(images)
            latents = torch.tanh(latents)  # 归一化到[-1,1]
        else:
            # 无编码器时使用可学习投影（从随机噪声学习）
            batch_size = images.shape[0]
            latents = torch.randn(
                batch_size, self._vision_latent_dim, device=images.device
            )
            latents = torch.tanh(latents)

        # 解码器重建
        recon = self.latent_to_pixels(latents)

        # 损失计算
        recon_loss = F.mse_loss(recon, images)
        # 边缘损失（捕捉结构信息）
        grad_x = torch.abs(F.avg_pool2d(images, 3, stride=1, padding=1) - images)
        grad_r = torch.abs(F.avg_pool2d(recon, 3, stride=1, padding=1) - recon)
        edge_loss = F.mse_loss(grad_r, grad_x) * 0.5
        # 潜空间正则（防止坍缩）
        latent_reg = torch.mean(latents ** 2) * 0.01

        total_loss = recon_loss + edge_loss + latent_reg

        # [P448] 可微画笔渲染对接：渲染(画笔)→生成(潜空间解码图) 同图
        brush_loss = None
        if getattr(self, "use_brush_render", False):
            try:
                brush_loss = self.brush_render_loss(latents)
            except Exception as e:  # noqa: BLE001 — L8 降级：渲染对接失败不阻塞主链
                logger.error("train_step 执行失败: %s", e)
                brush_loss = None
        if brush_loss is not None:
            total_loss = total_loss + brush_loss

        self._vision_total_steps += 1
        self._vision_last_loss = total_loss.item()
        self._vision_loss_history.append(total_loss.item())
        if len(self._vision_loss_history) > 100:
            self._vision_loss_history.pop(0)

        _metrics = {
            "vision_recon_loss": recon_loss.item(),
            "vision_edge_loss": edge_loss.item(),
            "vision_latent_reg": latent_reg.item(),
            "vision_total": total_loss.item(),
            "vision_steps": self._vision_total_steps,
        }
        _aux = {
            "vision_recon": recon_loss,
            "vision_edge": edge_loss,
        }
        if brush_loss is not None:
            _metrics["vision_brush_loss"] = float(brush_loss.item())
            _aux["vision_brush"] = brush_loss

        return TrainStepResult(
            loss=total_loss,
            metrics=_metrics,
            auxiliary_losses=_aux,
        )

    # ═══════════════════════════════════════════════════════════
    # 2. 编码器对接
    # ═══════════════════════════════════════════════════════════

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """图像→视觉潜空间编码（使用GenerativeVisionEncoder编码器）

        形成完整的编码-解码闭环：
          图像 → ConvEncoder → latent_z → ConvDecoder → 重建图像
          （latent_z即为系统对图像的"理解"）

        Args:
            image: [B,C,H,W] 或 [C,H,W] 图像

        Returns:
            latent: [B, vision_latent_dim] 视觉潜空间向量
        """
        if self._vision_encoder is None:
            # 无编码器时使用投影层作为替代
            if image.dim() == 3:
                image = image.unsqueeze(0)
            # 简单下采样+展平+投影
            x = F.adaptive_avg_pool2d(image, (8, 8))
            x = x.flatten(1)
            # 确保维度匹配
            if x.shape[1] != self._vision_state_dim:
                x = F.adaptive_avg_pool1d(
                    x.unsqueeze(1), self._vision_state_dim
                ).squeeze(1)
            return self.state_to_vision_latent(x)

        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.shape[-1] != self._vision_image_size:
            image = F.interpolate(
                image,
                size=(self._vision_image_size, self._vision_image_size),
                mode="bilinear",
                align_corners=False,
            )
        z = self._vision_encoder(image)
        return torch.tanh(z)

    def reconstruct_image(self, image: torch.Tensor) -> torch.Tensor:
        """图像编码→解码重建（验证理解程度）

        重建质量 = 理解程度的客观衡量

        Args:
            image: [B,C,H,W] 输入图像

        Returns:
            recon: [B,C,H,W] 重建图像
        """
        z = self.encode_image(image)
        return self.latent_to_pixels(z)

    def compute_reconstruction_quality(
        self, image: torch.Tensor
    ) -> Dict[str, float]:
        """计算重建质量指标

        Args:
            image: [B,C,H,W] 输入图像

        Returns:
            metrics: {"mse", "psnr", "ssim_approx"}
        """
        with torch.no_grad():
            recon = self.reconstruct_image(image)
            mse = F.mse_loss(recon, image).item()
            psnr = 10 * np.log10(1.0 / max(mse, 1e-10))
            # 简化SSIM（基于局部方差）
            mu_x = F.avg_pool2d(image, 8, stride=8)
            mu_y = F.avg_pool2d(recon, 8, stride=8)
            sigma_x = F.avg_pool2d(image ** 2, 8, stride=8) - mu_x ** 2
            sigma_y = F.avg_pool2d(recon ** 2, 8, stride=8) - mu_y ** 2
            sigma_xy = F.avg_pool2d(image * recon, 8, stride=8) - mu_x * mu_y
            ssim = torch.mean(
                (2 * mu_x * mu_y + 0.01) * (2 * sigma_xy + 0.01)
                / ((mu_x ** 2 + mu_y ** 2 + 0.01) * (sigma_x + sigma_y + 0.01))
            ).item()
        return {"mse": mse, "psnr": psnr, "ssim_approx": ssim}

    # ═══════════════════════════════════════════════════════════
    # 3. 真实摄像头数据支持
    # ═══════════════════════════════════════════════════════════

    def prepare_camera_batch(
        self, frames: List[np.ndarray], device: str = "cpu"
    ) -> Dict[str, torch.Tensor]:
        """将摄像头帧转换为训练批次

        Args:
            frames: List[np.ndarray]，每帧[H,W,C] BGR格式
            device: 目标设备

        Returns:
            batch: {"images": [B,C,H,W] 张量}
        """
        import torchvision.transforms as T

        transform = T.Compose([
            T.ToPILImage(),
            T.Resize((self._vision_image_size, self._vision_image_size)),
            T.ToTensor(),
        ])

        tensors = []
        for frame in frames:
            # BGR→RGB
            if frame.shape[-1] == 3:
                frame = frame[:, :, ::-1]
            tensors.append(transform(frame))

        images = torch.stack(tensors).to(device)
        return {"images": images, "vision_images": images}

    def vision_trainable_status(self) -> Dict[str, Any]:
        """视觉训练组件状态报告"""
        avg_loss = (
            np.mean(self._vision_loss_history)
            if self._vision_loss_history
            else 0.0
        )
        return {
            "component_name": self.get_component_name(),
            "encoder_enabled": self._vision_encoder is not None,
            "total_train_steps": self._vision_total_steps,
            "last_loss": self._vision_last_loss,
            "avg_loss_100": avg_loss,
            "trainable_params": sum(
                p.numel() for p in self.get_trainable_params()
            ),
            "interface": "TrainableComponent (WholeBrainTrainingEngine)",
        }
