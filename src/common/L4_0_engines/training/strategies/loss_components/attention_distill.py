# -*- coding: utf-8 -*-
"""
注意力模式蒸馏损失组件 — P345 train_step 损失组件化改造

从 train_step.py M9 提取：
  - 将语言模型的注意力模式扩散到视觉/音频编码器
  - 动态创建通道注意力层（SE-Block风格）
  - 双向 MSE：视觉/音频注意力 vs 语言投影注意力
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import LossComponent, LossContext, LossComponentRegistry

logger = logging.getLogger("LossComponents")


class AttentionDistillLoss(LossComponent):
    """注意力模式蒸馏：语言→视觉/音频跨模态注意力知识迁移"""

    name = "m9_attn_distill"
    description = "语言→感知注意力模式蒸馏（视觉+音频通道注意力对齐）"

    def __init__(self, weight: float = 0.05, **kwargs):
        super().__init__(weight=weight, **kwargs)
        # 动态创建的子模块（首次前向时初始化）
        self._vis_attn_layer = None
        self._aud_attn_layer = None
        self._lang_to_vis_proj = None
        self._lang_to_aud_proj = None

    def _get_encoder(self, name: str, ctx: LossContext) -> Optional[nn.Module]:
        """从 ctx 中查找编码器组件"""
        if ctx.model is not None and hasattr(ctx.model, 'layers'):
            if name in ctx.model.layers:
                enc = ctx.model.layers[name]
                if isinstance(enc, nn.Module):
                    return enc
        if ctx.extension_modules and name in ctx.extension_modules:
            enc = ctx.extension_modules[name]
            if isinstance(enc, nn.Module):
                return enc
        return None

    def _extract_lang_attention(self, hidden: torch.Tensor) -> tuple[Optional[torch.Tensor], int]:
        """从语言 hidden 提取注意力模式（std + LayerNorm）"""
        if not isinstance(hidden, torch.Tensor) or hidden.dim() < 2:
            return None, 0
        if hidden.dim() == 3:
            lang_pooled = hidden.std(dim=1)  # [batch, d_model]
        else:
            lang_pooled = hidden
        lang_attn = F.layer_norm(lang_pooled, lang_pooled.shape[-1:])
        return lang_attn, lang_attn.shape[-1]

    def _build_attn_layer(self, out_dim: int, device) -> nn.Module:
        """创建通道注意力层（SE-Block风格）"""
        mid_dim = max(8, out_dim // 4)
        layer = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, out_dim),
        ).to(device)
        nn.init.normal_(layer[-1].weight, std=0.1)
        nn.init.zeros_(layer[-1].bias)
        return layer

    def compute(self, ctx: LossContext) -> Optional[torch.Tensor]:
        if ctx.hidden is None:
            return None

        try:
            # 1. 提取语言注意力模式
            lang_attn, lang_attn_dim = self._extract_lang_attention(ctx.hidden)
            if lang_attn is None or lang_attn_dim == 0:
                return None

            total_loss = torch.tensor(0.0, device=ctx.hidden.device)
            count = 0

            # 2. 视觉分支
            if ctx.sensory_context is not None:
                vis_enc = self._get_encoder('vision_encoder', ctx)
                if vis_enc is not None:
                    # 获取视觉输出维度
                    with torch.no_grad():
                        tmp_out = vis_enc(ctx.sensory_context)
                        vis_out_dim = tmp_out.shape[-1] if tmp_out.dim() >= 1 else 128

                    if self._vis_attn_layer is None:
                        self._vis_attn_layer = self._build_attn_layer(vis_out_dim, ctx.hidden.device)

                    # 前向获取视觉特征
                    vis_feat = vis_enc(ctx.sensory_context)
                    if vis_feat.dim() == 3:
                        vis_feat = vis_feat.mean(dim=1)
                    elif vis_feat.dim() == 4:
                        vis_feat = vis_feat.mean(dim=[2, 3])

                    # 计算视觉通道注意力
                    vis_channel_attn = self._vis_attn_layer(vis_feat)

                    # 语言→视觉投影
                    if self._lang_to_vis_proj is None:
                        self._lang_to_vis_proj = nn.Linear(
                            lang_attn_dim, vis_channel_attn.shape[-1]
                        ).to(ctx.hidden.device)
                        nn.init.normal_(self._lang_to_vis_proj.weight, std=0.1)
                        nn.init.zeros_(self._lang_to_vis_proj.bias)

                    lang_in_vis = self._lang_to_vis_proj(lang_attn)
                    mse = F.mse_loss(vis_channel_attn, lang_in_vis)
                    total_loss = total_loss + mse
                    count += 1
                    logger.debug("[AttentionDistill] 视觉MSE: %.6f", mse.item())

            # 3. 音频分支
            if ctx.audio_context is not None:
                aud_enc = self._get_encoder('audio_encoder', ctx)
                if aud_enc is not None:
                    # 获取音频输出维度（含通道适配）
                    with torch.no_grad():
                        aud_in = ctx.audio_context
                        if aud_in.dim() == 3:
                            first_conv = None
                            if hasattr(aud_enc, 'conv_layers'):
                                first_conv = aud_enc.conv_layers[0]
                            elif isinstance(aud_enc, nn.Sequential):
                                for layer in aud_enc:
                                    if isinstance(layer, nn.Conv1d):
                                        first_conv = layer
                                        break
                            if first_conv is not None and hasattr(first_conv, 'in_channels') \
                                    and aud_in.shape[1] != first_conv.in_channels:
                                aud_in = aud_in.permute(0, 2, 1)
                                aud_in = F.interpolate(aud_in, size=first_conv.in_channels,
                                                      mode='linear', align_corners=False)
                                aud_in = aud_in.permute(0, 2, 1)
                        tmp_aud = aud_enc(aud_in)
                        aud_out_dim = tmp_aud.shape[-1] if tmp_aud.dim() >= 1 else 256

                    if self._aud_attn_layer is None:
                        self._aud_attn_layer = self._build_attn_layer(aud_out_dim, ctx.hidden.device)

                    # 前向获取音频特征（含通道适配）
                    aud_in_fwd = ctx.audio_context
                    if aud_in_fwd.dim() == 3:
                        first_conv = None
                        if hasattr(aud_enc, 'conv_layers'):
                            first_conv = aud_enc.conv_layers[0]
                        elif isinstance(aud_enc, nn.Sequential):
                            for layer in aud_enc:
                                if isinstance(layer, nn.Conv1d):
                                    first_conv = layer
                                    break
                        if first_conv is not None and hasattr(first_conv, 'in_channels') \
                                and aud_in_fwd.shape[1] != first_conv.in_channels:
                            aud_in_fwd = aud_in_fwd.permute(0, 2, 1)
                            aud_in_fwd = F.interpolate(aud_in_fwd, size=first_conv.in_channels,
                                                      mode='linear', align_corners=False)
                            aud_in_fwd = aud_in_fwd.permute(0, 2, 1)

                    aud_feat = aud_enc(aud_in_fwd)
                    if aud_feat.dim() == 3:
                        aud_feat = aud_feat.mean(dim=1)

                    aud_channel_attn = self._aud_attn_layer(aud_feat)

                    if self._lang_to_aud_proj is None:
                        self._lang_to_aud_proj = nn.Linear(
                            lang_attn_dim, aud_channel_attn.shape[-1]
                        ).to(ctx.hidden.device)
                        nn.init.normal_(self._lang_to_aud_proj.weight, std=0.1)
                        nn.init.zeros_(self._lang_to_aud_proj.bias)

                    lang_in_aud = self._lang_to_aud_proj(lang_attn)
                    mse = F.mse_loss(aud_channel_attn, lang_in_aud)
                    total_loss = total_loss + mse
                    count += 1
                    logger.debug("[AttentionDistill] 音频MSE: %.6f", mse.item())

            if count > 0:
                loss = total_loss / count
                logger.debug("[AttentionDistill] total loss=%.6f (%d个模态)", loss.item(), count)
                return loss
            return None
        except Exception as e:
            logger.warning("[AttentionDistill] 计算失败: %s", e)
            return None


LossComponentRegistry.register("m9_attn_distill", AttentionDistillLoss)
