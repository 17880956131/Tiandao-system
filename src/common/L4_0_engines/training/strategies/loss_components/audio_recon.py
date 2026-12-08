# -*- coding: utf-8 -*-
"""
音频重建损失组件 — P345 train_step 损失组件化改造

从 train_step.py M3 音频重建损失提取：
  - audio_encoder(audio_context) vs text_emb 的 MSE 对齐
  - 自动适配音频通道数
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class AudioReconLoss(LossComponent):
    """音频重建损失：让音频编码器输出对齐语言模型 hidden"""

    name = "audio_recon"
    description = "音频编码器输出与语言模型 hidden 的 MSE 对齐"

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        # 检查输入是否齐全
        if ctx.audio_context is None:
            return None
        if ctx.model is None or not hasattr(ctx.model, 'layers'):
            return None
        if 'audio_encoder' not in ctx.model.layers:
            return None
        if ctx.hidden is None:
            return None

        try:
            audio_enc = ctx.model.layers['audio_encoder']
            expected_channels = 80  # 默认

            # 探测音频编码器期望的输入通道数
            first_conv = None
            if hasattr(audio_enc, 'conv_layers'):
                first_conv = audio_enc.conv_layers[0]
            elif isinstance(audio_enc, torch.nn.Sequential):
                for layer in audio_enc:
                    if isinstance(layer, torch.nn.Conv1d):
                        first_conv = layer
                        break
            if first_conv is not None and hasattr(first_conv, 'in_channels'):
                expected_channels = first_conv.in_channels

            audio_in = ctx.audio_context
            # 通道不匹配时插值适配（确保梯度可流动）
            if audio_in.dim() == 3 and audio_in.shape[1] != expected_channels:
                audio_in = audio_in.permute(0, 2, 1)  # [B, L, C]
                audio_in = F.interpolate(
                    audio_in, size=expected_channels, mode='linear', align_corners=False
                )
                audio_in = audio_in.permute(0, 2, 1)  # [B, C, L]

            aud_emb = audio_enc(audio_in)
            if aud_emb.dim() == 3:
                aud_emb = aud_emb.mean(dim=1)
            text_emb = ctx.hidden.mean(dim=1)
            min_dim = min(aud_emb.shape[-1], text_emb.shape[-1])
            loss = F.mse_loss(aud_emb[:, :min_dim], text_emb[:, :min_dim])
            logger.debug("[AudioRecon] loss=%.4f", loss.item())
            return loss
        except Exception as e:
            logger.warning("[AudioRecon] 计算失败: %s", e)
            return None


# 注册到全局注册表
LossComponentRegistry.register("audio_recon", AudioReconLoss)
