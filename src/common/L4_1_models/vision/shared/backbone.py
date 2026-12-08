# -*- coding: utf-8 -*-
"""共享视觉 Transformer 骨干 — [P428] 结合点 4（VLA 跨模态共享骨干，P5）

Hi-DiT 设计（设计意图）：Latent Stream 与 Pixel Stream 共用同一套 Transformer 参数；
视觉感知（VLA）与视觉想象（ImaginationDrawingTrainer）注入同一实例时共用骨干。

  结构：patchify（Conv 8×8）→ 2 层 Transformer Block → 全局池化特征
  自监督：图像 → 骨干 → 重建头 → 图像（重建 MSE 训练视觉表征）
  共享：同一实例注入 VLA（感知前端）与想象（语义锚/感知损失）两侧

[P1055/P1056/P1057] 当前为声明桩（experimental）：invoke={}、无 default_config/params，
消费者 backbone=None 回退各自路径；跨独立实例为多份独立权重（假共享），配置层无
shared_modules/shared_from 接线。上述"共享"为设计目标，尚未由装配/共享证据闭环。

设计约束（P371/P373/P363）：
  - 独立共享层组件，标准 TrainableComponent 五项接口，配置驱动接入统一训练图
  - 两侧均为注入式（backbone=None 时回退原路径，零回归）
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent,
    TrainStepResult,
)


class _TransformerBlock(nn.Module):
    """轻量 Transformer Block：MHA + FFN（残差 + LayerNorm）"""

    def __init__(self, dim: int, heads: int = 4, ff_mult: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Linear(dim * ff_mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.ffn(self.norm2(x))
        return x


class SharedVisionBackbone(BaseTrainableComponent, BaseModule):
    """共享视觉 Transformer 骨干 — 视觉感知与视觉想象统一表征（P5）

    encode_image(images) -> (B, embed_dim) 全局视觉表征
    reconstruct(images) -> (B, 3, H, W) 重建图像（自监督训练目标）

    batch 键名（标准）：
      - images: 输入图像 [B, 3, H, W]（自监督重建目标，缺省零 loss 降级）
    """

    def __init__(
        self,
        image_size: int = 64,
        channels: int = 3,
        embed_dim: int = 128,
        num_layers: int = 2,
        heads: int = 4,
        **kwargs,
    ):
        BaseTrainableComponent.__init__(self)
        BaseModule.__init__(self, name="SharedVisionBackbone", **kwargs)

        self.image_size = image_size
        self.channels = channels
        self.embed_dim = embed_dim

        # patchify: 8×8 patch → token（64×64 → 8×8=64 tokens）
        self.patch_embed = nn.Conv2d(channels, embed_dim, kernel_size=8, stride=8)
        n_tokens = (image_size // 8) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, embed_dim) * 0.02)

        # Transformer 骨干（共享参数核心）
        self.blocks = nn.ModuleList(
            [_TransformerBlock(embed_dim, heads) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(embed_dim)

        # 自监督重建头（骨干训练信号）
        self.recon_head = nn.Linear(embed_dim, channels * image_size * image_size)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(m.weight, gain=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ---- 共享感知/想象接口 ----
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """图像 → 全局视觉表征 (B, embed_dim)

        视觉感知（VLA）与视觉想象（语义锚/感知损失）共用此路径。
        """
        if images.dim() == 3:
            images = images.unsqueeze(0)
        H, W = self.image_size, self.image_size
        if images.shape[-2:] != (H, W):
            images = F.interpolate(images, size=(H, W), mode="bilinear",
                                   align_corners=False)
        tokens = self.patch_embed(images)  # (B, dim, H/8, W/8)
        B = tokens.shape[0]
        tokens = tokens.flatten(2).transpose(1, 2)  # (B, n_tokens, dim)
        tokens = tokens + self.pos_embed
        for blk in self.blocks:
            tokens = blk(tokens)
        feats = self.out_norm(tokens)
        return feats.mean(dim=1)  # (B, embed_dim) 全局池化

    def reconstruct(self, images: torch.Tensor) -> torch.Tensor:
        """图像 → 骨干 → 重建（自监督目标）→ (B, 3, H, W)"""
        if images.dim() == 3:
            images = images.unsqueeze(0)
        feat = self.encode_image(images)
        img = self.recon_head(feat).view(
            -1, self.channels, self.image_size, self.image_size)
        return torch.sigmoid(img)

    # ---- P373 标准接口 ----
    def get_component_name(self) -> str:
        return "shared_vision_backbone"

    def get_train_config(self):
        """[P373] 训练配置（引擎梯度裁剪使用 max_grad_norm）。
        优先返回装配注入的 train_config；未注入时回落组件默认闸门。"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if self._train_config is not None:
            return self._train_config
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=True,
            learning_rate=1e-3,
            weight_decay=1e-5,
            freeze=False,
            max_grad_norm=1.0,
        )

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """自监督重建训练：图像 → 骨干 → 重建 → MSE（骨干表征学习）"""
        images = batch.get("images")
        if images is None:
            images = batch.get("target_image")
        if images is None:
            loss = self.pos_embed.sum() * 0.0  # 安全降级：零 loss
            return TrainStepResult(loss=loss, metrics={"backbone_recon_loss": 0.0})

        if not torch.is_tensor(images):
            images = torch.as_tensor(images, dtype=torch.float32)
        images = images.float()
        if images.dim() == 3:
            images = images.unsqueeze(0)
        recon = self.reconstruct(images)
        loss = F.mse_loss(recon, images[: recon.shape[0]])
        return TrainStepResult(
            loss=loss,
            metrics={"backbone_recon_loss": float(loss.item())},
        )


__all__ = ["SharedVisionBackbone"]
