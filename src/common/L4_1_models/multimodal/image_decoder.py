# -*- coding: utf-8 -*-
"""图像解码器 — 场景 latent → 图像（模型侧自持生图，torch 可训练）

全脑生图双轨专项（2026-08-21）出口 B：模型侧必须拥有自持生图能力。
- 输入：脑内场景表征（scene latent，世界模型/想象力产出的语义向量）
- 输出：图像 (channels, image_size, image_size)
- 结构：MLP 扩展 → reshape → ConvTranspose 上采样 → Tanh
- 可训练：登记 brain_trainable_components 进统一训练图（merge_loss_into_main 同图）

对齐：numpy 版 LightweightImageGenerator（matrix/variants/multimodal.py，generation 1 deprecated）
→ ImageDecoder（generation 2 active，torch 可训练前延伸）。

[P428 执行] 2026-09-30：结合点 1（HF Pixel Predictor 轻量适配）
  - 新增 PixelRefineHead：ImageDecoder 输出后接高频残差精修（同尺寸，接口不变）
  - 可选 4× 超分出口 refine_upsample()（64×64 → 256×256，对齐 Hi-DiT 渐进上采样）
  - enable_refine=False 可关闭（零回归）
"""
from __future__ import annotations

import torch
import torch.nn as nn

from common.L3_0_base import BaseModule, DecoderContractMixin


class PixelRefineHead(nn.Module):
    """HF Pixel Predictor 轻量适配（P428 结合点 1）

    Hi-DiT 像素流 = 晚期低噪声阶段高频细节精修。本头做同尺寸适配：
      - 精修路径：x_final = x_coarse + refine(x_coarse)（残差学习，尺寸不变）
      - 超分路径：Conv + PixelShuffle×2 + GroupNorm + SiLU 渐进 4× 上采样
    ~50K 参数，远小于完整 AdaLN 版（~7M），适配本机 16GB 显存。
    """

    def __init__(self, channels: int = 3, hidden: int = 32):
        super().__init__()
        self.conv_in = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, 1, 1),
            nn.GroupNorm(4, hidden), nn.SiLU(),
        )
        self.conv_mid = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.GroupNorm(4, hidden), nn.SiLU(),
        )
        self.conv_out = nn.Conv2d(hidden, channels, 3, 1, 1)
        # 渐进 4× 上采样（2 级 PixelShuffle）
        self.upsample = nn.Sequential(
            nn.Conv2d(hidden, hidden * 4, 3, 1, 1), nn.PixelShuffle(2),
            nn.GroupNorm(4, hidden), nn.SiLU(),
            nn.Conv2d(hidden, hidden * 4, 3, 1, 1), nn.PixelShuffle(2),
            nn.GroupNorm(4, hidden), nn.SiLU(),
            nn.Conv2d(hidden, channels, 3, 1, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=0.05)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_coarse: torch.Tensor) -> torch.Tensor:
        """同尺寸高频残差精修：x_final = x_coarse + refine(x_coarse)"""
        f = self.conv_mid(self.conv_in(x_coarse))
        return x_coarse + self.conv_out(f)

    def refine_upsample(self, x_coarse: torch.Tensor) -> torch.Tensor:
        """可选 4× 超分：64×64 → 256×256（对齐 Hi-DiT 渐进上采样）"""
        f = self.conv_in(x_coarse)
        return torch.tanh(self.upsample(f))


class ImageDecoder(nn.Module, DecoderContractMixin, BaseModule):
    """图像解码器 — 场景 latent → 图像（torch 可训练）

    forward(latent) -> image (B, channels, image_size, image_size)
    训练目标（统一训练图挂接）：场景 latent → 图像 → 感知编码回 latent 的循环一致损失。
    """

    def __init__(
        self,
        latent_dim: int = 128,
        hidden_dim: int = 512,
        image_size: int = 64,
        channels: int = 3,
        grid: int = 8,
        output_variance: bool = False,  # 是否输出不确定性（空间活跃性）
        enable_refine: bool = True,  # [P428] 是否启用像素精修头（False=零回归）
        **kwargs,
    ):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name="ImageDecoder", **kwargs)
        self._init_decoder_contract("image", "image")

        self.latent_dim = latent_dim
        self.image_size = image_size
        self.channels = channels
        self.grid = grid  # 特征图初始网格 (grid, grid)
        self.output_variance = output_variance  # 空间活跃性开关
        self.enable_refine = enable_refine  # [P428] 像素精修开关

        mid = grid * grid * 128
        # 场景 latent → 特征图
        self.expand = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, mid),
            nn.GELU(),
        )

        # 特征图 (128, grid, grid) → 中间特征
        cur = grid
        deconv_layers = []
        c_in = 128
        # 逐级 2× 上采样直到 image_size（末层保持尺寸）
        while cur * 2 <= image_size:
            c_out = max(channels * 8, c_in // 2)
            deconv_layers.append(nn.ConvTranspose2d(c_in, c_out, 4, 2, 1))
            deconv_layers.append(nn.GELU())
            c_in = c_out
            cur *= 2
        self.deconv_base = nn.Sequential(*deconv_layers)

        # 均值头（最终输出均值）
        self.mean_head = nn.Sequential(
            nn.ConvTranspose2d(c_in, channels, 3, 1, 1),  # 保持尺寸
            nn.Tanh()
        )

        # 方差头（可选，空间活跃性用）
        if output_variance:
            self.logvar_head = nn.Sequential(
                nn.ConvTranspose2d(c_in, channels, 3, 1, 1),  # 保持尺寸
            )

        # [P428] 像素精修头（HF Pixel Predictor 轻量适配，残差精修 + 可选超分）
        if enable_refine:
            self.refine_head = PixelRefineHead(channels=channels)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_uniform_(m.weight, a=0.01)

    def forward(self, latent: torch.Tensor, sample: bool = True):
        """latent: (B, latent_dim) → image: (B, channels, image_size, image_size)

        Args:
            latent: 输入latent向量
            sample: 是否采样（True=带随机性，False=只输出均值）
                    只有output_variance=True时才有效

        Returns:
            如果output_variance=False:
                image: (B, C, H, W)
            如果output_variance=True:
                (image, mean, logvar) 三元组
        """
        x = self.expand(latent)
        x = x.view(-1, 128, self.grid, self.grid)
        x = self.deconv_base(x)

        mean = self.mean_head(x)

        # [P428] 像素精修：高频残差（同尺寸，接口不变）
        if getattr(self, "enable_refine", False) and hasattr(self, "refine_head"):
            mean = self.refine_head(mean)

        if not self.output_variance:
            # 向后兼容：原来的调用方式
            return mean

        # 概率输出模式：空间活跃性
        logvar = self.logvar_head(x)

        if sample and self.training:
            # 重参数化采样
            std = torch.exp(0.5 * logvar)
            noise = torch.randn_like(std)
            image = mean + std * noise
        else:
            image = mean

        return image, mean, logvar

    def train_loop_consistency_loss(self, latent: torch.Tensor,
                                    encoder) -> torch.Tensor:
        """循环一致损失：解码出图像 → 感知编码回 latent → MSE

        用于统一训练图挂接（merge_loss_into_main 同图 backward）。
        encoder: 感知编码器（latent_from_image(image) -> latent）
        """
        img = self.forward(latent)
        recon = encoder(img)
        return torch.nn.functional.mse_loss(recon, latent)

    def refine_upsample(self, latent: torch.Tensor) -> torch.Tensor:
        """[P428] 可选 4× 超分出口：场景 latent → 256×256 精修图像

        对齐 Hi-DiT 像素流渐进上采样（64×64 → 256×256），仅精修头启用时可用。
        """
        x = self.expand(latent)
        x = x.view(-1, 128, self.grid, self.grid)
        x = self.deconv_base(x)
        coarse = self.mean_head(x)
        if not (getattr(self, "enable_refine", False) and hasattr(self, "refine_head")):
            return coarse
        return self.refine_head.refine_upsample(coarse)


__all__ = ["ImageDecoder", "PixelRefineHead"]
