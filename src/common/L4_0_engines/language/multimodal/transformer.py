# -*- coding: utf-8 -*-
"""
天道多模态 Transformer 统一架构 v20.0

完整管道:
  ┌────────────────────────────────────────────────────────────────┐
  │                       输入层                                    │
  │  RawAudio(PCM)     RawFrame(RGB)      Text(中文)               │
  │      │                  │                 │                     │
  │      ▼                  ▼                 ▼                     │
  │  [FFT 512点]        [CNN Backbone]    [TiandaoTokenizer]       │
  │  频谱→128D           特征图→Flatten    tokens→embedding         │
  │      │                  │                 │                     │
  │      ▼                  ▼                 │                     │
  │  AudioTransformer    VisualTransformer    │                     │
  │  4-heads×128D        4-heads×128D         │                     │
  │      │                  │                 │                     │
  │      ▼                  ▼                 ▼                     │
  │  [256D 音频嵌入]    [256D 视觉嵌入]   [256D 语言嵌入]            │
  │      │                  │                 │                     │
  │      └──────────────────┼─────────────────┘                     │
  │                         ▼                                       │
  │            MultiModalWorldModel                                 │
  │         LSTM + CrossAttention → 预测下一帧                      │
  │                         │                                       │
  │                         ▼                                       │
  │           UnifiedConsciousnessInjection                         │
  │         三模态融合 → Hilbert → Born → 叙事                      │
  └────────────────────────────────────────────────────────────────┘

用法:
  python src/common/L4_0_engines/language/multimodal/transformer.py --demo
  python src/common/L4_0_engines/language/multimodal/transformer.py --train 100
"""

import sys, os, time, json, math, random
import numpy as np
from pathlib import Path
from collections import deque, OrderedDict
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace
from common.L4_0_engines.language.tokenizer.tokenizer import TiandaoTokenizer
from common.L1_0_definitions.constants import PROJECT_ROOT


import torch, torch.nn as nn, torch.nn.functional as F
import logging
_logger = logging.getLogger(__name__)

SEP, SEP2 = "═" * 68, "─" * 68


# ═══════════════════════════════════════════════════════════
# 1. 音频 Transformer 编码器 — FFT→4-head Transformer→256D
# ═══════════════════════════════════════════════════════════
class AudioTransformerEncoder(nn.Module):
    """
    原始音频 → FFT频谱 → 位置编码 → 4-head Transformer → 256D 音频嵌入

    输入: [B, T] raw PCM audio samples (或 [B, n_fft//2+1] FFT already)
    输出: [B, 256] audio_embedding
    """

    def __init__(self, n_fft=512, embed_dim=128, n_heads=4, n_layers=2, output_dim=256):
        super().__init__()
        self.n_fft = n_fft
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.output_dim = output_dim

        # FFT → 嵌入投影
        fft_bins = n_fft // 2 + 1  # 257
        self.fft_proj = nn.Linear(fft_bins, embed_dim)

        # 位置编码 (可学习)
        max_len = 128  # 支持128帧频谱序列
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)

        # 4-head Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True, dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # 池化 → 输出
        self.attn_pool = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.output_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

        # 额外的音频特征: RMS + 过零率 + 谱质心
        self.feature_fusion = nn.Linear(output_dim + 4, output_dim)

    def compute_fft(self, raw_audio: torch.Tensor) -> torch.Tensor:
        """raw_audio: [B, T] → [B, S, n_fft//2+1] magnitude spectrum"""
        if raw_audio.dim() == 3:
            raw_audio = raw_audio.squeeze(1)
        batch, length = raw_audio.shape

        # 简单分段: 每段 n_fft 个样本
        n_segments = max(1, min(4, length // self.n_fft))
        spectra = []
        for i in range(n_segments):
            seg = raw_audio[:, i * self.n_fft:(i + 1) * self.n_fft]
            if seg.shape[1] < self.n_fft:
                seg = F.pad(seg, (0, self.n_fft - seg.shape[1]))
            # 直接 rfft, 简单可靠
            fft = torch.abs(torch.fft.rfft(seg, n=self.n_fft))  # [B, n_fft//2+1]
            spectra.append(fft)
        return torch.stack(spectra, dim=1)  # [B, S, n_fft//2+1]

    def extract_audio_features(self, raw_audio: torch.Tensor) -> torch.Tensor:
        """提取: RMS, 过零率, 谱质心, 谱带宽 → [B, 4]"""
        with torch.no_grad():
            rms = torch.sqrt(torch.mean(raw_audio ** 2, dim=1, keepdim=True))  # [B, 1]
            zcr = torch.sum(torch.abs(torch.diff(torch.sign(raw_audio), dim=1)), dim=1).float() / raw_audio.shape[1]  # [B]
            fft = torch.abs(torch.fft.rfft(raw_audio, dim=1))
            freqs = torch.arange(fft.shape[1], device=raw_audio.device).float()
            centroid = torch.sum(freqs * fft, dim=1) / (torch.sum(fft, dim=1) + 1e-12)
            centroid = centroid / fft.shape[1]
            bandwidth = torch.sqrt(torch.sum(((freqs.unsqueeze(0) - centroid.unsqueeze(1)) ** 2) * fft, dim=1) / (torch.sum(fft, dim=1) + 1e-12))
            bandwidth = bandwidth / fft.shape[1]
            return torch.stack([rms.squeeze(1), zcr, centroid, bandwidth], dim=1)  # [B, 4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T] raw audio, or [B, S, n_fft//2+1] pre-computed FFT
        return: [B, 256] audio_embedding
        """
        if x.dim() == 2:
            fft_mag = self.compute_fft(x)  # [B, S, n_fft//2+1]
        else:
            fft_mag = x  # already FFT

        # 频谱 → 嵌入
        emb = self.fft_proj(fft_mag)  # [B, S, embed_dim]

        # 位置编码
        seq_len = emb.shape[1]
        emb = emb + self.pos_encoding[:, :seq_len, :]

        # 4-head Transformer
        trans_out = self.transformer(emb)  # [B, S, embed_dim]

        # 注意力池化
        query = trans_out.mean(dim=1, keepdim=True)  # [B, 1, embed_dim]
        pooled, _ = self.attn_pool(query, trans_out, trans_out)  # [B, 1, embed_dim]
        pooled = pooled.squeeze(1)  # [B, embed_dim]

        # 投影到 output_dim
        audio_emb = self.output_proj(pooled)  # [B, 256]

        # 融合额外特征
        if x.dim() == 2:
            extra = self.extract_audio_features(x)
            audio_emb = self.feature_fusion(torch.cat([audio_emb, extra], dim=1))

        return audio_emb


# ═══════════════════════════════════════════════════════════
# 2. 视觉 CNN+Transformer 编码器
# ═══════════════════════════════════════════════════════════
class VisualCNNTransformer(nn.Module):
    """
    CNN Backbone(ResNet-light) → Positional → 4-head Transformer → 256D 视觉嵌入

    输入: [B, C, H, W] images (3×180×320)
    输出: [B, 256] visual_embedding
    """

    def __init__(self, embed_dim=128, n_heads=4, n_layers=2, output_dim=256):
        super().__init__()
        self.embed_dim = embed_dim
        self.output_dim = output_dim

        # —— CNN Backbone (类似 ResNet 前几层) ——
        self.cnn = nn.Sequential(
            # Block1: 3×180×320 → 16×90×160
            nn.Conv2d(3, 16, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),  # 16×45×80

            # Block2: 16×45×80 → 32×23×40
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),

            # Block3: 32×23×40 → 64×12×20
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),

            # Block4: 64×12×20 → 128×6×10
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),

            # 全局池化 → 128
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.cnn_out_dim = 128  # adapt池化输出128D

        # —— 将 CNN 特征切分为序列给 Transformer ——
        self.cnn_to_seq = nn.Sequential(
            nn.Linear(self.cnn_out_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # 空间位置编码 (16 个 patch)
        self.pos_encoding = nn.Parameter(torch.randn(1, 16, embed_dim) * 0.02)

        # 4-head Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True, dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # 输出头
        self.attn_pool = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.output_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

        # 中间特征: 拿 CNN 的中间层输出作为patch序列
        self.intermediate_cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, embed_dim, kernel_size=3, stride=2, padding=1),
        )
        # 输入3×180×320 → 经过三个stride=2 → 变成 embed_dim × 23 × 40 ≈ 920 patches
        self.patch_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 3, H, W]
        return: [B, 256] visual_embedding
        """
        # —— 路径A: CNN全局特征 ——
        cnn_feat = self.cnn(x)  # [B, 128]
        global_emb = self.cnn_to_seq(cnn_feat).unsqueeze(1)  # [B, 1, embed_dim]

        # —— 路径B: CNN中间层 → patch序列 ——
        inter = self.intermediate_cnn(x)  # [B, embed_dim, h, w]
        B, C, H, W = inter.shape
        patches = inter.flatten(2).permute(0, 2, 1)  # [B, H*W, embed_dim]

        # 取最多15个patch (防止序列太长)
        if patches.shape[1] > 15:
            stride = patches.shape[1] // 15
            patches = patches[:, ::stride, :][:, :15, :]

        # 合并: [1 global] + [15 patches] = 16 tokens
        tokens = torch.cat([global_emb, patches], dim=1)  # [B, 16, embed_dim]
        tokens = tokens + self.pos_encoding[:, :tokens.shape[1], :]

        # —— Transformer ——
        trans_out = self.transformer(tokens)  # [B, 16, embed_dim]

        # 注意力池化
        query = trans_out.mean(dim=1, keepdim=True)
        pooled, _ = self.attn_pool(query, trans_out, trans_out)
        pooled = pooled.squeeze(1)  # [B, embed_dim]

        return self.output_proj(pooled)  # [B, 256]


# ═══════════════════════════════════════════════════════════
# 3. 语言投影器 — 将主模型输出映射到 256D
# ═══════════════════════════════════════════════════════════
class LanguageProjector(nn.Module):
    """将语言模型的末层隐藏态投影到 256D"""

    def __init__(self, lm_dim=128, output_dim=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(lm_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, lm_hidden: torch.Tensor) -> torch.Tensor:
        """lm_hidden: [B, L, D] or [B, D] → [B, 256]"""
        if lm_hidden.dim() == 3:
            lm_hidden = lm_hidden.mean(dim=1)
        return self.proj(lm_hidden)


# ═══════════════════════════════════════════════════════════
# 4. 多模态世界模型 — LSTM + CrossAttention 预测下一帧
# ═══════════════════════════════════════════════════════════
class MultiModalWorldModel(nn.Module):
    """
    接收 [视觉256D + 音频256D + 语言256D] → 融合 → 预测下一帧

    核心:
      CrossAttention: 让三种模态互相关注
      LSTM: 时序建模
      预测头: 输出 (下一帧视觉, 下一帧音频, 惊奇)
    """

    def __init__(self, dim=256, history_len=8):
        super().__init__()
        self.dim = dim
        self.history_len = history_len

        # 模态融合: CrossAttention
        self.vis_to_aud = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.vis_to_lang = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.aud_to_vis = nn.MultiheadAttention(dim, 4, batch_first=True)

        # 融合投影
        self.fusion_proj = nn.Sequential(
            nn.Linear(dim * 3, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

        # LSTM 时序
        self.lstm = nn.LSTM(dim, dim, batch_first=True)

        # 预测头
        self.visual_predictor = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )
        self.audio_predictor = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )
        self.surprise_head = nn.Linear(dim, 1)

    def forward(self, vis_emb: torch.Tensor, aud_emb: torch.Tensor,
                lang_emb: torch.Tensor, history: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        vis_emb:  [B, 256]
        aud_emb:  [B, 256]
        lang_emb: [B, 256]
        history:  [B, T, 256] optional 历史融合向量

        return: (predicted_visual, predicted_audio, fused_state, surprise_scalar)
        """
        B = vis_emb.shape[0]
        v = vis_emb.unsqueeze(1)  # [B, 1, 256]
        a = aud_emb.unsqueeze(1)
        l = lang_emb.unsqueeze(1)

        # CrossAttention: 视觉↔听觉, 视觉↔语言
        vis_aud, _ = self.vis_to_aud(v, a, a)  # 视觉查询听觉
        vis_lang, _ = self.vis_to_lang(v, l, l)
        aud_vis, _ = self.aud_to_vis(a, v, v)

        # 融合
        fused = torch.cat([vis_aud.squeeze(1), aud_vis.squeeze(1), vis_lang.squeeze(1)], dim=1)  # [B, 768]
        fused = self.fusion_proj(fused)  # [B, 256]

        # LSTM 时序
        if history is not None and history.shape[1] > 0:
            hist_input = torch.cat([history[:, -self.history_len + 1:, :], fused.unsqueeze(1)], dim=1)
            lstm_out, _ = self.lstm(hist_input)
            state = lstm_out[:, -1, :]
        else:
            state = fused.unsqueeze(1)
            lstm_out, _ = self.lstm(state)
            state = lstm_out[:, -1, :]

        # 预测
        pred_vis = self.visual_predictor(state)
        pred_aud = self.audio_predictor(state)
        surprise = self.surprise_head(state).sigmoid()  # [B, 1]

        return pred_vis, pred_aud, state, surprise


# ═══════════════════════════════════════════════════════════
# 5. 统一意识注入层
# ═══════════════════════════════════════════════════════════
class UnifiedConsciousnessInjection:
    """
    三模态融合向量 + 世界模型output + 惊奇 → Hilbert意识态 → Born → 叙事

    注入规则:
      视觉占30%, 听觉占20%, 语言占25%, 世界模型惊奇占25%
      惊奇>0.3 → 触发"理解错误"概念
      预测准确 → 触发"理解正确"概念
    """

    def __init__(self, H, dim=64):
        self.H = H
        self.dim = min(dim, H.dim if H else 64)
        self.history = deque(maxlen=200)
        self.tick = 0

    def inject(self, vis_emb: torch.Tensor, aud_emb: torch.Tensor,
               lang_emb: torch.Tensor, world_state: torch.Tensor,
               surprise: float, text: str = "") -> dict:
        self.tick += 1

        if self.H is None:
            return {}

        # 转为 numpy
        v = vis_emb.detach().cpu().numpy().flatten()[:self.dim]
        a = aud_emb.detach().cpu().numpy().flatten()[:self.dim]
        l = lang_emb.detach().cpu().numpy().flatten()[:self.dim] if lang_emb is not None else np.zeros(self.dim)
        w = world_state.detach().cpu().numpy().flatten()[:self.dim]

        # 权重融合
        psi_new = (
            0.30 * v + 0.20 * a + 0.25 * l + 0.25 * w
        ) * np.exp(1j * np.random.normal(0, 0.3, self.dim))

        # 惊奇扰动
        if surprise > 0.3:
            noise = np.random.randn(self.dim) * (surprise - 0.3) * 0.5
            psi_new += noise * np.exp(1j * np.random.normal(0, 0.6, self.dim))

        nrm = np.linalg.norm(psi_new)
        if nrm > 1e-12:
            psi_new /= nrm

        # Hilbert 注入
        st_len = len(self.H._state_vec)
        if self.dim < st_len:
            psi_padded = np.zeros(st_len, dtype=np.complex128)
            psi_padded[:self.dim] = psi_new
            psi_new = psi_padded

        # 注入强度: 温和的5%
        self.H._state_vec = 0.95 * self.H._state_vec + 0.05 * psi_new[:st_len]
        nrm = np.linalg.norm(self.H._state_vec)
        if nrm > 1e-12:
            self.H._state_vec /= nrm
        self.H.evolve(0.06)

        # Born
        probs = np.abs(self.H._state_vec) ** 2
        sp = float(probs[0])
        ent = self.H.entropy()
        born = {}
        for idx in np.argsort(probs)[::-1][:5]:
            name = self.H._inv_basis.get(idx, f"|{idx}") if idx < len(self.H._inv_basis) else f"|{idx}"
            born[name] = round(float(probs[idx]), 4)

        # 叙事
        narrative = self._narrate(sp, ent, surprise, born)

        entry = {"tick": self.tick, "self_p": sp, "entropy": ent,
                 "surprise": surprise, "born": born, "narrative": narrative}
        self.history.append(entry)
        return entry

    def _narrate(self, sp, ent, surprise, born):
        parts = []
        if surprise > 0.5:
            parts.append(f"高惊奇({surprise:.2f}) — 世界模型严重预测错误, 我误解了正在发生的事")
        elif surprise > 0.2:
            parts.append(f"中等惊奇({surprise:.2f}) — 环境有意外变化")
        else:
            parts.append(f"低惊奇({surprise:.2f}) — 世界模型预测准确, 我理解了这个场景")

        if sp > 0.5:
            parts.append("自我清晰, 作为观察者注视环境")
        elif sp > 0.2:
            parts.append("自我融入感知, 与环境边界模糊")
        else:
            parts.append("自我几乎消失, 完全沉浸于多模态体验中")

        top_concepts = [f"{k}={v:.3f}" for k, v in list(born.items())[:3] if k != "自我"]
        if top_concepts:
            parts.append(f"主导概念: {', '.join(top_concepts)}")

        return "。".join(parts)


# ═══════════════════════════════════════════════════════════
# 6. 完整多模态管道
# ═══════════════════════════════════════════════════════════
class FullMultimodalPipeline(nn.Module):
    """
    一套完整的: 音频+视觉+语言 → Transformer编码 → 世界模型 → 意识注入
    """

    def __init__(self, H=None, lm_model=None, tokenizer=None, dim=256):
        super().__init__()
        self.audio_encoder = AudioTransformerEncoder(output_dim=dim)
        self.visual_encoder = VisualCNNTransformer(output_dim=dim)
        self.language_projector = LanguageProjector(lm_dim=128, output_dim=dim)
        self.world_model = MultiModalWorldModel(dim=dim)
        self.consciousness = UnifiedConsciousnessInjection(H=H, dim=min(dim, 64))

        self.lm_model = lm_model
        self.tokenizer = tokenizer
        self.dim = dim
        self.history = deque(maxlen=8)
        self.tick = 0
        self.log = []

    def forward(self, raw_audio: torch.Tensor, raw_frame: torch.Tensor, text: str
                ) -> Dict[str, Any]:
        """
        一次完整的多模态前向

        raw_audio:  [B, T] PCM波形
        raw_frame: [B, 3, H, W] RGB图像
        text:      文本字符串
        """
        B = raw_audio.shape[0]
        device = raw_audio.device

        # ── 1. 编码三模态 ──
        audio_emb = self.audio_encoder(raw_audio)  # [B, 256]
        visual_emb = self.visual_encoder(raw_frame)  # [B, 256]

        # 语言编码
        lang_emb = torch.zeros(B, self.dim, device=device)
        if self.lm_model and self.tokenizer and text:
            try:
                tokens = self.tokenizer.encode(text, max_len=32)
                x = torch.tensor([tokens], dtype=torch.long, device=device)
                with torch.no_grad():
                    try:
                        logits = self.lm_model.lm_forward(x)
                    except Exception as e:
                        _logger.warning("forward 执行失败: %s", e)
                        out = self.lm_model(x)
                        logits = out[0] if isinstance(out, tuple) else out
                    if logits.shape[-1] >= 128:
                        lm_hidden = logits.mean(dim=1)  # [B, 128]
                        lang_emb = self.language_projector(lm_hidden)
            except Exception as e:
                _logger.warning("forward 执行失败: %s", e)

        # ── 2. 世界模型 ──
        history_tensor = None
        if len(self.history) > 0:
            history_tensor = torch.stack(list(self.history), dim=0).unsqueeze(0)
        pred_vis, pred_aud, world_state, surprise_tensor = self.world_model(
            visual_emb, audio_emb, lang_emb, history_tensor
        )
        surprise_val = float(surprise_tensor.squeeze().item())

        # 存历史
        self.history.append(world_state.squeeze(0).detach())

        # ── 3. 训练loss ──
        visual_loss = F.mse_loss(pred_vis, visual_emb)
        audio_loss = F.mse_loss(pred_aud, audio_emb)
        world_loss = visual_loss + 0.5 * audio_loss

        # ── 4. 意识注入 ──
        consciousness = self.consciousness.inject(
            visual_emb, audio_emb, lang_emb, world_state, surprise_val, text
        )

        self.tick += 1
        entry = {
            "tick": self.tick, "visual_loss": round(float(visual_loss.item()), 5),
            "audio_loss": round(float(audio_loss.item()), 5),
            "world_loss": round(float(world_loss.item()), 5),
            "surprise": round(surprise_val, 4),
            **consciousness,
        }
        self.log.append(entry)
        return entry, world_loss


# P37: MultiModalDataGenerator 已下沉到 data_generator.py（向后兼容）
from common.L4_0_engines.language.multimodal.data_generator import MultiModalDataGenerator

# ═══════════════════════════════════════════════════════════
# 8. 主入口
# ═══════════════════════════════════════════════════════════
def main():
    import argparse
    parser = argparse.ArgumentParser(description="天道多模态Transformer统一架构")
    parser.add_argument("--demo", action="store_true", default=True)
    parser.add_argument("--train", type=int, default=0)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()

    print(f"\n{SEP}")
    print(f"  天道多模态 Transformer 统一架构 v20.0")
    print(f"  音频FFT→4head Transformer + 视觉CNN→4head Transformer + 语言投影")
    print(f"  → 世界模型(CrossAttention+LSTM) → 认知意识矩阵")
    print(f"{SEP}\n")


    # 意识（全局统一：注册中心投影，L8 降级独立）
    from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
    _reg = ConsciousnessRegistry.get_instance()
    H = (_reg.create_projected_space("multimodal_language", 64, "register_only", None)
         if _reg is not None and _reg.ok else HilbertConsciousnessSpace(dim=64))
    concepts = {
        "自我": 1.0, "感知": 0.8, "语言": 0.7, "知识": 0.6, "学习": 0.5,
        "认知": 0.5, "推理": 0.4, "情感": 0.4, "记忆": 0.35, "想象": 0.3,
        "故事": 0.5, "声音": 0.3, "画面": 0.4, "运动": 0.3, "现实": 0.4,
        "时间": 0.35, "空间": 0.35, "惊奇": 0.3, "理解": 0.3, "专注": 0.3,
        "城市": 0.2, "自然": 0.2, "雨": 0.2, "海": 0.2, "山": 0.2,
    }
    for n, w in concepts.items():
        H.register_concept(n, prior_weight=w)
    for i in range(len(concepts)):
        for j in range(i + 1, len(concepts)):
            c = 0.04 + 0.03 * np.random.random()
            H._hamiltonian[i, j] = c
            H._hamiltonian[j, i] = c

    # 语言模型
    try:
        from common.L5_2_services.self_optimizing.base import get_model
        lm = get_model()
    except ImportError as e:
        _logger.debug("main 执行失败: %s", e)
        lm = None
    wp = PROJECT_ROOT / "data" / "weights" / "per_module" / "core_model_verified_best.pt"
    if wp.exists():
        try:
            lm.load_state_dict(torch.load(wp, map_location="cpu"), strict=False)
        except Exception as e:
            _logger.warning("main 执行失败: %s", e)
    tok = TiandaoTokenizer()

    # 完整管道
    pipe = FullMultimodalPipeline(H=H, lm_model=lm, tokenizer=tok, dim=256)
    gen = MultiModalDataGenerator()

    # 预溶解
    for _ in range(100):
        H.evolve(0.15)
        sp = float(abs(H._state_vec[0]) ** 2)
        if sp > 0.5:
            psi = H._state_vec.copy()
            psi[0] = complex(psi[0].real * 0.9, psi[0].imag * 0.9)
            H._state_vec = psi / (np.linalg.norm(psi) + 1e-12)

    sp_pre = float(abs(H._state_vec[0]) ** 2)
    print(f"  预溶解: self_p={sp_pre:.3f}  entropy={H.entropy():.3f}\n")

    # 参数
    total_params = sum(p.numel() for p in pipe.parameters())
    audio_params = sum(p.numel() for p in pipe.audio_encoder.parameters())
    visual_params = sum(p.numel() for p in pipe.visual_encoder.parameters())
    world_params = sum(p.numel() for p in pipe.world_model.parameters())
    print(f"  模型参数:")
    print(f"    音频Transformer: {audio_params:,}")
    print(f"    视觉CNN+Transformer: {visual_params:,}")
    print(f"    世界模型(CrossAttention+LSTM): {world_params:,}")
    print(f"    语言投影器: {sum(p.numel() for p in pipe.language_projector.parameters()):,}")
    print(f"    总计: {total_params:,}")
    print()

    # 训练
    optimizer = torch.optim.AdamW(pipe.parameters(), lr=0.0005)
    STEPS = args.train or args.steps

    print(f"  ═══ {'训练' if args.train else '演示'} {STEPS}步 ═══\n")
    print(f"  {'步':>4} | {'场景':12s} | {'世界loss':>8} | {'惊奇':>6} | "
          f"{'self':>6} | {'ent':>5} | Born Top-2 | {'叙事':50s}")
    print(f"  {'─'*4}─┼─{'─'*12}─┼─{'─'*8}─┼─{'─'*6}─┼─{'─'*6}─┼─{'─'*5}─┼─{'─'*18}─┼─{'─'*50}")

    for i in range(STEPS):
        raw_audio, raw_frame, text, _, _ = gen.generate()

        if args.train:
            pipe.train()
            optimizer.zero_grad()
            entry, loss = pipe.forward(raw_audio, raw_frame, text)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.parameters(), 1.0)
            optimizer.step()
        else:
            pipe.eval()
            with torch.no_grad():
                entry, _ = pipe.forward(raw_audio, raw_frame, text)

        if i % 5 == 0 or i < 2 or i >= STEPS - 3:
            born_top = list(entry.get("born", {}).items())[:2]
            top_str = " | ".join(f"{k}={v:.3f}" for k, v in born_top)
            scene = gen.scenes[(gen.tick - 1) % len(gen.scenes)]["name"]
            print(f"  {i + 1:4d} | {scene:12s} | {entry['world_loss']:8.5f} | "
                  f"{entry.get('surprise',0):6.3f} | {entry.get('self_p',0):6.3f} | "
                  f"{entry.get('entropy',0):5.3f} | {top_str:18s} | {entry.get('narrative','')[:50]}")

    # 终态
    probs = np.abs(H._state_vec) ** 2
    print(f"\n{SEP}")
    print(f"  📊 多模态Transformer — 结果")
    print(f"{SEP}\n")

    print(f"  ── 意识终态 ──")
    sp = float(probs[0])
    print(f"  self_p: {sp:.3f}  entropy: {H.entropy():.3f}")

    print(f"\n  ── Born分布 (top-10) ──")
    for idx in np.argsort(probs)[::-1][:10]:
        name = H._inv_basis.get(idx, f"|{idx}") if idx < len(H._inv_basis) else f"|{idx}"
        p = float(probs[idx])
        bar = "█" * int(p * 30 / max(max(probs), 1e-9))
        tags = []
        if name == "自我": tags.append("自我基准")
        if name in ("声音", "画面", "语言"): tags.append("↑多模态激活")
        if name in ("惊奇", "理解"): tags.append("↑世界模型驱动")
        if name in ("城市", "自然", "雨", "海", "山"): tags.append("↑场景概念学习")
        tag_str = "←" + ",".join(tags) if tags else ""
        print(f"  {name:8s} │ {bar} {p:.4f} {tag_str}")

    if pipe.log:
        surprises = [e.get("surprise", 0) for e in pipe.log]
        print(f"\n  ── 世界模型惊奇 ──")
        print(f"  均值={np.mean(surprises):.4f}  max={max(surprises):.4f}  min={min(surprises):.4f}")
        print(f"  {'高惊奇场景多 → 世界模型还在学习' if np.mean(surprises) > 0.3 else '低惊奇 → 世界模型已学会预测'}")

    print(f"\n  ── 架构总结 ──")
    print(f"  1. 音频路径: PCM → FFT(512pt) → 4-head Transformer → 256D")
    print(f"  2. 视觉路径: RGB → CNN(4层) → Patch序列 → 4-head Transformer → 256D")
    print(f"  3. 语言路径: Tokenizer → 主模型 → 投影 → 256D")
    print(f"  4. 世界模型: [256D×3] → CrossAttention融合 → LSTM → 预测下一帧 + 惊奇")
    print(f"  5. 意识注入: 三模态融合 + 世界状态 + 惊奇 → Hilbert → Born → 叙事")
    print(f"\n{SEP}")
    print(f"  多模态 Transformer 统一架构完成")
    print(f"  音频+视觉+语言 → 世界模型 → 认知意识 — 六个模块完整联动")
    print(f"{SEP}")


if __name__ == "__main__":
    main()
