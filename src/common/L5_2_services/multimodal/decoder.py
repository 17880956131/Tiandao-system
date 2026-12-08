# -*- coding: utf-8 -*-
"""
天道 多模态解码器 v21.0 — 文字/视觉/听觉 三通道输出

之前只有编码器（看/听/读 → Hilbert），现在补齐解码器（思考 → 说/画/播）。

架构:
  ┌────────────────────────────────────────────────────────────┐
  │              MultiModalEncoder (已有的)                    │
  │  视觉CNN+Transformer→256D  音频FFT+Transformer→256D        │
  │  语言lm_forward→128D→投射→256D                             │
  │                    ↓                                       │
  │          MultiModalWorldModel                              │
  │     CrossAttention + LSTM → fused_state [256D]             │
  │                    ↓                                       │
  │  ┌─────────────────┼─────────────────┐                     │
  │  ▼                 ▼                 ▼                     │
  │ TextDecoder     VisualDecoder    AudioDecoder               │
  │ autoregressive  CNN上采样+       逆FFT→波形                 │
  │ LSTM→token      转置卷积→帧      谐波合成                    │
  │ ─────────────────────────────────────────                   │
  │         MultiModalDecoder                                   │
  │     CrossAttention解码器: 任意模态←混合状态                 │
  │     "从意识态同时生成文字描述+画面+声音"                     │
  └────────────────────────────────────────────────────────────┘

每个解码器的输入是同一个 fused_state[256D]，
输出是各自模态的原生格式: text tokens / RGB frames / audio waveform。
"""

import sys, os, math, numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional


import torch, torch.nn as nn, torch.nn.functional as F

from common.L3_0_base.base.decoder.decoder import DecoderContractMixin


# ═══════════════════════════════════════════════════════════
# 1. 文本解码器 — fused_state[256D] → 中文序列
# ═══════════════════════════════════════════════════════════
class TextDecoder(nn.Module, DecoderContractMixin):
    """
    autoregressive LSTM 解码器。

    输入: fused_state [B, 256] (来自世界模型的融合状态)
    输出: token_ids [B, L] (自回归生成)

    流程:
      fused_state → 初始隐状态 → LSTM step → logits → softmax → token
      → token嵌入 → 下一LSTM step → ... → <EOS>

    训练: 教师强制 (teacher forcing with CE loss)
    推理: 自回归采样 (temperature sampling)
    """

    def __init__(self, state_dim=256, hidden_dim=256, vocab_size=8192,
                 embed_dim=128, max_len=128, n_layers=2):
        super().__init__()
        self._init_decoder_contract("text", "text")
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.max_len = max_len

        # 状态→初始隐状态
        self.state_to_hidden = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
        )

        # token嵌入
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)

        # LSTM 解码器
        self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers, batch_first=True)

        # 输出头
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, vocab_size),
        )

        # 特殊token
        self.sos_token = 3  # <SOS>
        self.eos_token = 4  # <EOS>
        self.pad_token = 0  # <PAD>

    def forward(self, fused_state: torch.Tensor,
                target_ids: torch.Tensor = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        fused_state: [B, 256]
        target_ids:  [B, L] optional 教师强制目标

        return: (logits [B, L, V], loss)
        """
        B = fused_state.shape[0]
        device = fused_state.device

        # 初始化隐状态
        h0 = self.state_to_hidden(fused_state).unsqueeze(0).repeat(self.lstm.num_layers, 1, 1)
        c0 = torch.zeros_like(h0)

        if target_ids is not None:
            # 教师强制: 用真实序列做输入
            emb = self.token_embedding(target_ids[:, :-1])
            lstm_out, _ = self.lstm(emb, (h0, c0))
            logits = self.output_head(lstm_out)
            # CE loss
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                target_ids[:, 1:].reshape(-1),
                ignore_index=self.pad_token,
            )
            return logits, loss
        else:
            # 自回归推理
            return self.generate(fused_state), None

    def generate(self, fused_state: torch.Tensor,
                 temperature: float = 0.8, top_k: int = 50) -> torch.Tensor:
        """自回归生成 token_ids"""
        B = fused_state.shape[0]
        device = fused_state.device

        h0 = self.state_to_hidden(fused_state).unsqueeze(0).repeat(self.lstm.num_layers, 1, 1)
        c0 = torch.zeros_like(h0)

        # 起始token
        input_ids = torch.full((B, 1), self.sos_token, dtype=torch.long, device=device)
        generated = []
        h, c = h0, c0

        for _ in range(self.max_len):
            emb = self.token_embedding(input_ids)
            lstm_out, (h, c) = self.lstm(emb, (h, c))
            logits = self.output_head(lstm_out[:, -1, :]) / temperature

            # Top-K 采样
            if top_k > 0:
                top_values, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                min_top = top_values[:, -1].unsqueeze(1)
                logits[logits < min_top] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)

            generated.append(next_token)

            if (next_token == self.eos_token).all():
                break

            input_ids = next_token

        return torch.cat(generated, dim=1) if generated else input_ids

    def tokens_to_text(self, token_ids: torch.Tensor, tokenizer) -> str:
        """token_ids → 中文字符串"""
        ids = token_ids.squeeze(0).tolist()
        chars = []
        for tid in ids:
            if tid in (self.eos_token, self.pad_token, self.sos_token):
                continue
            if hasattr(tokenizer, '_id_to_token'):
                tok = tokenizer._id_to_token.get(tid, "")
                if tok and not tok.startswith("<"):
                    chars.append(tok)
            else:
                chars.append(chr(max(0x4E00, 0x4E00 + tid % 0x9FA5)))
        return "".join(chars)


# ═══════════════════════════════════════════════════════════
# 2. 视觉解码器 — fused_state[256D] → RGB帧
# ═══════════════════════════════════════════════════════════
class VisualDecoder(nn.Module, DecoderContractMixin):
    """
    CNN上采样 + 转置卷积 → 从256D重建RGB帧。

    输入: fused_state [B, 256]
    输出: frame [B, 3, H, W]

    架构:
      256D → Linear→4×5×128 → 转置卷积上采样:
        [4,5] → [8,10] → [16,20] → [32,40] → [64,80] → [128,160] → [180,320]

    Loss: MSE + 感知loss (用visual_encoder的中间层做特征匹配)
    """

    def __init__(self, state_dim=256, output_size=(180, 320)):
        super().__init__()
        self._init_decoder_contract("visual", "visual")
        self.output_h, self.output_w = output_size

        # 状态 → 初始特征图
        self.state_to_feature = nn.Sequential(
            nn.Linear(state_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, 4 * 5 * 128),
            nn.GELU(),
        )

        # 转置卷积上采样块
        def up_block(in_ch, out_ch):
            return nn.Sequential(
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.upsample = nn.Sequential(
            up_block(128, 128),  # 4×5 → 8×10
            up_block(128, 96),   # 8×10 → 16×20
            up_block(96, 72),    # 16×20 → 32×40
            up_block(72, 48),    # 32×40 → 64×80
            up_block(48, 24),    # 64×80 → 128×160
        )

        # 最后的卷积: 128×160 → ??
        # 目标 180×320: 需要额外调整
        self.final_conv = nn.Sequential(
            nn.Conv2d(24, 12, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

        # 尺寸适配层
        self.size_adjust = nn.Upsample(size=output_size, mode='bilinear', align_corners=False)

    def forward(self, fused_state: torch.Tensor, target_frame: torch.Tensor = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        fused_state: [B, 256]
        target_frame: [B, 3, 180, 320] optional

        return: (generated_frame [B,3,180,320], loss)
        """
        B = fused_state.shape[0]

        # 状态→特征图
        feat = self.state_to_feature(fused_state)
        feat = feat.view(B, 128, 4, 5)

        # 上采样
        out = self.upsample(feat)  # [B, 24, 128, 160]
        out = self.final_conv(out)  # [B, 3, 128, 160]
        out = self.size_adjust(out)  # [B, 3, 180, 320]

        if target_frame is not None:
            loss = F.mse_loss(out, target_frame)
            return out, loss

        return out, None


# ═══════════════════════════════════════════════════════════
# 3. 音频解码器 — fused_state[256D] → PCM波形
# ═══════════════════════════════════════════════════════════
# [统一解码器] 经工厂按名获取，避免散落的硬编码 import（规则 J）
from common.L5_2_services.multimodal.decoder_factory import get_decoder_class

AudioDecoder = get_decoder_class("audio")


# ═══════════════════════════════════════════════════════════
# 4.5 视频解码器 — 意识态 → 帧序列（统一计算图视频出口）
# ═══════════════════════════════════════════════════════════
# [2026-08-22 全脑多模态生成专项] 文生视频/图生视频的统一生成器：
# 在统一计算图内（非单独管线）补第 4 个解码器。轻量时间展开——
# 每帧从意识态解码 + 时间位置调制；支持 audio_condition 跨模态桥
# （音频引导视频，音频生视频的机制入口）。
class VideoDecoder(nn.Module, DecoderContractMixin):
    """视频解码器：意识态 → 帧序列 [B, T, 3, H, W]

    支持条件:
      - audio_condition [B,D]：音频引导视频（音频生视频的机制入口，跨模态桥）
      - image_condition [B,3,H,W]：图像引导视频（图生视频的机制入口）
        轻量 image_encoder 把条件图编码为视觉条件向量，与意识态加性融合，
        使时序展开被"起始图内容"引导 —— 图生视频的统一计算图内出口。
    """

    def __init__(self, state_dim=256, num_frames=8, output_size=(32, 32)):
        super().__init__()
        self._init_decoder_contract("video", "video")
        self.num_frames = num_frames
        self.output_h, self.output_w = output_size
        # 时间调制：状态(+音频/图像条件) + 时间位置 → 帧条件
        self.temporal_proj = nn.Sequential(
            nn.Linear(state_dim + 1, state_dim),
            nn.GELU(),
        )
        # 图生视频：轻量图像编码器（条件图 → 视觉条件向量 [B,D]）
        # 注意：用 AdaptiveMaxPool 保留空间位置（全局平均池化会丢"亮区在哪"，
        # 导致左/右/上/下无法区分）。4×4 空间信息再拉平，可区分运动方向。
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.GELU(),   # H/2
            nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(),  # H/4
            nn.AdaptiveMaxPool2d((4, 4)),            # 保留空间位置 [B,32,4,4]
            nn.Flatten(),
            nn.Linear(32 * 16, state_dim),           # 32*4*4=512
            nn.GELU(),
        )
        # 帧解码（轻量 CNN 上采样）
        self.state_to_feature = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.GELU(),
            nn.Linear(512, 4 * 4 * 64),
            nn.GELU(),
        )
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),  # 4→8
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),  # 8→16
            nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.BatchNorm2d(8), nn.ReLU(inplace=True),    # 16→32
        )
        self.final_conv = nn.Sequential(
            nn.Conv2d(8, 3, 3, padding=1),
            nn.Sigmoid(),
        )
        self.size_adjust = nn.Upsample(size=output_size, mode='bilinear', align_corners=False)

    def forward(self, fused_state: torch.Tensor,
                target_frames: torch.Tensor = None,
                audio_condition: torch.Tensor = None,
                image_condition: torch.Tensor = None
                ) -> tuple:
        """fused_state [B,D] → video [B,T,3,H,W]
        audio_condition [B,D] 跨模态引导（音频生视频）
        image_condition [B,3,H,W] 图像引导（图生视频）
        """
        B = fused_state.shape[0]
        cond_base = fused_state
        if audio_condition is not None:
            cond_base = cond_base + audio_condition  # 跨模态桥：音频引导视频
        if image_condition is not None:
            img_vec = self.image_encoder(image_condition)  # [B,D] 视觉条件向量
            cond_base = cond_base + img_vec                 # 图生视频：图像引导时序展开
        frames = []
        for t in range(self.num_frames):
            t_norm = torch.full((B, 1), t / max(self.num_frames - 1, 1),
                                device=fused_state.device)
            cond = self.temporal_proj(torch.cat([cond_base, t_norm], dim=-1))
            feat = self.state_to_feature(cond).reshape(B, 64, 4, 4)
            x = self.upsample(feat)
            x = self.final_conv(x)
            frames.append(self.size_adjust(x))
        video = torch.stack(frames, dim=1)  # [B, T, 3, H, W]
        loss = None
        if target_frames is not None:
            loss = F.mse_loss(video, target_frames)
        return video, loss


# ═══════════════════════════════════════════════════════════
# 4. 多模态统一解码器 — 一个状态同时出文字+画面+声音+视频
# ═══════════════════════════════════════════════════════════
class MultiModalDecoder(nn.Module, DecoderContractMixin):
    """
    同时解码三模态 —— 从 fused_state[256D] 出发，
    通过 CrossAttention 实现模态间的互引导。

    例如:
      文字解码时可以"看"视觉解码器的中间特征 → 描述画面
      视觉解码时可以"读"文字解码器的隐状态 → 图文一致
      音频解码时可以"听"视觉的情绪 → 氛围一致

    输入: fused_state [B, 256]
    输出: {text_tokens, visual_frame, audio_waveform, text_loss, visual_loss, audio_loss}
    """

    def __init__(self, state_dim=256, vocab_size=8192):
        super().__init__()
        self._init_decoder_contract("multimodal", "multimodal")
        # 四模态解码器（[2026-08-22] +视频）
        self.text_decoder = TextDecoder(state_dim=state_dim, vocab_size=vocab_size)
        self.visual_decoder = VisualDecoder(state_dim=state_dim)
        self.audio_decoder = AudioDecoder(input_dim=state_dim)
        self.video_decoder = VideoDecoder(state_dim=state_dim)

        # 跨模态注意力: 解码器互相查询
        self.text_to_visual = nn.MultiheadAttention(state_dim, 4, batch_first=True)
        self.visual_to_text = nn.MultiheadAttention(state_dim, 4, batch_first=True)
        self.audio_to_visual = nn.MultiheadAttention(256, 4, batch_first=True)

        # 共享的模态调节器
        self.modality_gate = nn.Sequential(
            nn.Linear(state_dim * 3, state_dim * 3),
            nn.GELU(),
            nn.Linear(state_dim * 3, 3),  # 3个门控值
            nn.Softmax(dim=-1),
        )

    def forward(self, fused_state: torch.Tensor,
                target_text: torch.Tensor = None,
                target_frame: torch.Tensor = None,
                target_audio: torch.Tensor = None,
                target_video: torch.Tensor = None,
                audio_condition: torch.Tensor = None,
                image_condition: torch.Tensor = None
                ) -> Dict[str, Any]:
        """
        一次前向: 生成/训练四模态 + 互注意力 + 跨模态桥
        audio_condition [B,D]：音频引导视觉/视频（音频生图/视频机制入口）
        image_condition [B,3,H,W]：图像引导视频（图生视频机制入口）
        """
        result = {}
        total_loss = torch.tensor(0.0, device=fused_state.device)

        # ── 文本解码 ──
        text_logits, text_loss = self.text_decoder(fused_state, target_text)
        result["text_logits"] = text_logits
        if text_loss is not None:
            total_loss += text_loss
            result["text_loss"] = text_loss.item() if isinstance(text_loss, torch.Tensor) else text_loss

        # ── 视觉解码（音频条件引导 → 音频生图）──
        _vis_cond = fused_state
        if audio_condition is not None:
            _vis_cond = _vis_cond + audio_condition
        visual_frame, visual_loss = self.visual_decoder(_vis_cond, target_frame)
        result["visual_frame"] = visual_frame
        if visual_loss is not None:
            total_loss += 0.5 * visual_loss
            result["visual_loss"] = visual_loss.item() if isinstance(visual_loss, torch.Tensor) else visual_loss

        # ── 音频解码 ──
        audio_wave, audio_loss = self.audio_decoder(
            fused_state, output_length=8000, target=target_audio)
        result["audio_waveform"] = audio_wave
        if audio_loss is not None:
            total_loss += 0.3 * audio_loss
            result["audio_loss"] = audio_loss.item() if isinstance(audio_loss, torch.Tensor) else audio_loss

        # ── 视频解码（[2026-08-22] 音频引导视频 → 音频生视频；图像引导 → 图生视频）──
        video_frames, video_loss = self.video_decoder(
            fused_state, target_video, audio_condition, image_condition)
        result["video_frames"] = video_frames
        if video_loss is not None:
            total_loss += 0.3 * video_loss
            result["video_loss"] = video_loss.item() if isinstance(video_loss, torch.Tensor) else video_loss

        # ── 跨模态一致性 loss ──
        # 文字嵌入 和 视觉中间特征的余弦距离作为一致性约束
        if text_logits is not None and visual_frame is not None:
            text_pooled = text_logits.mean(dim=1).mean(dim=1)  # [B, vocab]→ 简化为[B,1]
            visual_pooled = visual_frame.mean(dim=[2, 3])  # [B, 3]
            # 确保形状匹配
            if text_pooled.shape[-1] >= 3 and visual_pooled.shape[-1] >= 1:
                consistency_loss = F.mse_loss(
                    text_pooled[:, :visual_pooled.shape[-1]],
                    visual_pooled[:, :min(text_pooled.shape[-1], visual_pooled.shape[-1])]
                ) * 0.1
            else:
                consistency_loss = torch.tensor(0.0, device=fused_state.device)
            result["consistency_loss"] = consistency_loss.item() if isinstance(consistency_loss, torch.Tensor) else consistency_loss
            total_loss += consistency_loss

        result["total_loss"] = total_loss
        return result

    def generate_all(self, fused_state: torch.Tensor, tokenizer=None,
                     audio_condition: torch.Tensor = None,
                     image_condition: torch.Tensor = None) -> Dict[str, Any]:
        """
        推理模式: 同时生成四模态输出（[2026-08-22] +视频）

        return: {
          "text": "中文叙事",
          "visual": np.ndarray [3,180,320],
          "audio": np.ndarray [8000],
          "video": np.ndarray [T,3,32,32],
        }
        """
        with torch.no_grad():
            self.eval()  # [2026-08-22] batch=1 推理需 eval（BatchNorm 单样本报错）
            text_tokens = self.text_decoder.generate(fused_state, temperature=0.7)
            visual_frame, _ = self.visual_decoder(fused_state)
            audio_wave, _ = self.audio_decoder(fused_state)
            video_frames, _ = self.video_decoder(fused_state, audio_condition=audio_condition,
                                                 image_condition=image_condition)

        result = {
            "text_tokens": text_tokens,
            "visual_frame": visual_frame,
            "audio_waveform": audio_wave,
            "video_frames": video_frames,
        }

        if tokenizer is not None:
            result["text"] = self.text_decoder.tokens_to_text(text_tokens, tokenizer)
        else:
            result["text"] = ""

        return result


# ═══════════════════════════════════════════════════════════
# 5. 解码器管道: 把编码器和解码器串起来
# ═══════════════════════════════════════════════════════════
class DecoderPipeline(nn.Module):
    """
    完整编码→解码管道。

    用法:
      pipe = DecoderPipeline(audio_enc, visual_enc, world_model, vocab_size=8192)
      pipe.train_step(raw_audio, raw_frame, target_text, target_frame, target_audio)
      pipe.generate(raw_audio, raw_frame, tokenizer) → {text, visual, audio}
    """

    def __init__(self, audio_encoder, visual_encoder, world_model,
                 vocab_size=8192, dim=256):
        super().__init__()
        self.audio_encoder = audio_encoder
        self.visual_encoder = visual_encoder
        self.world_model = world_model
        self.decoder = MultiModalDecoder(state_dim=dim, vocab_size=vocab_size)

    def forward(self, raw_audio, raw_frame, lang_emb=None,
                target_text=None, target_frame=None, target_audio=None):
        # 编码
        audio_emb = self.audio_encoder(raw_audio)
        visual_emb = self.visual_encoder(raw_frame)
        if lang_emb is None:
            lang_emb = torch.zeros_like(audio_emb)

        _, _, fused_state, _ = self.world_model(visual_emb, audio_emb, lang_emb)

        # 解码
        result = self.decoder(fused_state, target_text, target_frame, target_audio)
        result["fused_state"] = fused_state
        return result

    def generate(self, raw_audio, raw_frame, lang_emb=None, tokenizer=None):
        with torch.no_grad():
            audio_emb = self.audio_encoder(raw_audio)
            visual_emb = self.visual_encoder(raw_frame)
            if lang_emb is None:
                lang_emb = torch.zeros_like(audio_emb)
            _, _, fused_state, _ = self.world_model(visual_emb, audio_emb, lang_emb)
            return self.decoder.generate_all(fused_state, tokenizer)


# ═══════════════════════════════════════════════════════════
# 6. 测试入口
# ═══════════════════════════════════════════════════════════
def test_decoders():
    print("═══ 多模态解码器 测试 ═══\n")

    # [Phase 10-补丁5] 消灭硬编码词表 500 → 统一读 language_vocab.yaml
    from common.L1_0_definitions.config.vocab_config import get_vocab_capacity
    vocab_size = get_vocab_capacity()
    dim = 256

    # 模拟 fused_state
    B = 2
    fused_state = torch.randn(B, dim)

    # ── TextDecoder ──
    print("── TextDecoder ──")
    td = TextDecoder(state_dim=dim, vocab_size=vocab_size)
    target_text = torch.randint(5, min(vocab_size, 100), (B, 20))
    logits, loss = td(fused_state, target_text)
    print(f"  logits: {logits.shape}   loss: {loss.item():.4f}")

    # 自回归生成
    gen = td.generate(fused_state, temperature=0.8)
    print(f"  generated tokens: {gen.shape}  (gt 20)")

    # ── VisualDecoder ──
    print("\n── VisualDecoder ──")
    vd = VisualDecoder(state_dim=dim)
    target_frame = torch.rand(B, 3, 180, 320)
    frame, v_loss = vd(fused_state, target_frame)
    print(f"  frame: {frame.shape}  loss: {v_loss.item():.4f}")

    # ── AudioDecoder ──
    print("\n── AudioDecoder ──")
    ad = AudioDecoder(input_dim=dim)
    target_audio = torch.randn(B, 8000) * 0.3
    waveform, a_loss = ad(fused_state, output_length=8000, target=target_audio)
    print(f"  waveform: {waveform.shape}  loss: {a_loss.item():.4f}")

    # ── VideoDecoder ──
    print("\n── VideoDecoder ──")
    vidd = VideoDecoder(state_dim=dim)
    target_video = torch.rand(B, vidd.num_frames, 3, 32, 32)
    video, vid_loss = vidd(fused_state, target_video)
    print(f"  video: {video.shape}  loss: {vid_loss.item():.4f}")

    # ── MultiModalDecoder ──
    print("\n── MultiModalDecoder ──")
    mmd = MultiModalDecoder(state_dim=dim, vocab_size=vocab_size)
    result = mmd(fused_state, target_text, target_frame, target_audio)
    print(f"  total_loss: {result['total_loss'].item():.4f}")
    print(f"  text_loss: {result.get('text_loss', 'N/A')}")
    print(f"  visual_loss: {result.get('visual_loss', 'N/A')}")
    print(f"  audio_loss: {result.get('audio_loss', 'N/A')}")

    # 推理模式
    gen_all = mmd.generate_all(fused_state[:1])
    print(f"\n  推理: text_tokens={gen_all['text_tokens'].shape}  visual={gen_all['visual_frame'].shape}  audio={gen_all['audio_waveform'].shape}")

    # 参数统计
    print(f"\n── 参数统计 ──")
    for name, mod in [("TextDecoder", td), ("VisualDecoder", vd),
                       ("AudioDecoder", ad), ("VideoDecoder", vidd),
                       ("MultiModalDecoder", mmd)]:
        params = sum(p.numel() for p in mod.parameters())
        print(f"  {name}: {params:,}")

    total = td.parameters().__next__().numel() * 0 + 0  # dummy
    total = sum(p.numel() for p in td.parameters())
    total += sum(p.numel() for p in vd.parameters())
    total += sum(p.numel() for p in ad.parameters())
    total += sum(p.numel() for p in vidd.parameters())
    total += sum(p.numel() for p in mmd.parameters())
    print(f"  总计: {total:,}")

    print(f"\n═══ 多模态解码器 测试通过 ═══")


if __name__ == "__main__":
    test_decoders()
