# -*- coding: utf-8 -*-
"""频率-概率增强的四头Transformer

架构补充设计（2026-08-28 用户提出）：
  四头Transformer = Q + K + V + I(意图)
  频率编码 + 概率编码 作为架构补充，不是替代

补充点：
  1. 概率编码层：
     - token概率分布(softmax) → 神经元发放概率 → 调制I头注意力权重
     - 概率是频率的起点

  2. 频率编码层：
     - 神经振荡频段位置编码 (delta/theta/alpha/beta/gamma)
     - 多头频率分工：8个头映射到不同频率波段
     - 频率是概率的确定

  3. I头增强：
     - 意图头对接认知意识矩阵 + 概率调制 + 频率门控
     - 实现"概率→频率→注意力"的神经形态计算

  4. 输出层：
     - logits → probability → frequency → spikes → TTS
     - 闭环：ASR识别 → 频率→概率 → 回馈I头

关系：
  频率编码和概率编码不替代Transformer的序列建模能力，
  而是作为输入/输出接口和注意力调制机制，
  让Transformer能处理跨模态的神经形态信号。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L4_1_models.integrations.frequency_probability_encoder import (
    FrequencyProbabilityEncoder,
    NEURAL_BANDS,
)
import logging
_logger = logging.getLogger(__name__)


class ProbabilityEncoding(nn.Module):
    """概率编码层：token概率分布 → 神经元发放概率 → 调制信号

    概率是频率的起点：softmax输出的概率分布决定每个神经元的发放概率。
    """

    def __init__(self, d_model: int = 512, vocab_size: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        # 概率→d_model投影
        self.prob_projection = nn.Sequential(
            nn.Linear(vocab_size, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
        )

        # 概率门控（调制I头）
        self.prob_gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )

        # [P152优化] prob_gate→vocab投影，让prob_encoding参数参与最终logits计算
        self.prob_gate_vocab_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, vocab_size),
            nn.Tanh(),
        )

        # 概率→频率映射参数
        self.f_max = 100.0  # 最大发放频率 Hz

    def forward(self, logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            logits: (B, seq_len, vocab_size) 或 (B, vocab_size)

        Returns:
            {
                "probabilities": softmax概率,
                "prob_encoding": 概率编码向量 (B, seq_len, d_model),
                "prob_gate": 概率门控 (B, seq_len, d_model),
                "firing_rates": 发放频率 (B, seq_len, vocab_size),
            }
        """
        if logits.dim() == 2:
            logits = logits.unsqueeze(1)  # (B, 1, vocab_size)

        # 概率分布
        probabilities = F.softmax(logits, dim=-1)

        # 概率→频率映射（rate coding）
        # f = f_max * normalize(log(p))
        log_probs = torch.log(probabilities + 1e-8)
        log_probs = log_probs - log_probs.min(dim=-1, keepdim=True)[0]
        log_probs = log_probs / (log_probs.max(dim=-1, keepdim=True)[0] + 1e-8)
        firing_rates = log_probs * self.f_max

        # 概率编码向量
        prob_encoding = self.prob_projection(probabilities)

        # 概率门控
        prob_gate = self.prob_gate(prob_encoding)

        # [P152优化] prob_gate→vocab投影，让prob_encoding参数参与最终logits
        prob_gate_vocab = self.prob_gate_vocab_proj(prob_gate)  # (B, seq_len, vocab_size)

        return {
            "probabilities": probabilities,
            "prob_encoding": prob_encoding,
            "prob_gate": prob_gate,
            "prob_gate_vocab": prob_gate_vocab,
            "firing_rates": firing_rates,
        }


class FrequencyEncoding(nn.Module):
    """频率编码层：神经振荡频段位置编码 + 多头频率分工

    频率是概率的确定：概率分布通过发放频率产生可观测的神经振荡。
    """

    # 8个注意力头 → 5个神经波段 + 3个混合波段
    HEAD_FREQ_BANDS = [
        ("delta", 2.0),    # 头0: 句子级
        ("theta", 6.0),    # 头1: 词语级
        ("alpha", 10.0),   # 头2: 注意力
        ("beta", 20.0),    # 头3: 运动/发音
        ("gamma", 60.0),   # 头4: 感知细节
        ("delta_theta", 4.0),  # 头5: 混合
        ("alpha_beta", 15.0),  # 头6: 混合
        ("gamma_high", 80.0),  # 头7: 高频细节
    ]

    def __init__(self, d_model: int = 512, max_len: int = 512, num_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.num_heads = num_heads

        # 频率位置编码（替代/增强传统sinusoidal位置编码）
        self.freq_pos_encoding = self._build_frequency_position_encoding()

        # 多头频率调制参数
        self.head_freq_modulators = nn.ParameterList([
            nn.Parameter(torch.randn(d_model) * 0.02)
            for _ in range(num_heads)
        ])

        # 频率通道投影（音频/视觉频率特征→d_model）
        self.freq_channel_proj = nn.Sequential(
            nn.Linear(128, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
        )

    def _build_frequency_position_encoding(self) -> torch.Tensor:
        """构建基于神经振荡的频率位置编码

        不同于传统sinusoidal（固定频率递增），这里用5个神经波段的叠加。
        """
        pe = torch.zeros(self.max_len, self.d_model)
        position = torch.arange(0, self.max_len, dtype=torch.float).unsqueeze(1)

        # 5个波段的中心频率
        band_freqs = [2.0, 6.0, 10.0, 20.0, 60.0]  # delta/theta/alpha/beta/gamma
        d_per_band = (self.d_model // len(band_freqs)) // 2 * 2  # 确保偶数，sin/cos对齐

        for i, freq in enumerate(band_freqs):
            div_term = torch.exp(
                torch.arange(0, d_per_band, 2).float() *
                (-math.log(10000.0) / max(d_per_band, 1))
            )
            start = i * d_per_band
            end = start + d_per_band
            if end > self.d_model:
                end = self.d_model
                d_per_band_actual = end - start
                div_term = div_term[:d_per_band_actual//2]
            pe[:, start:end:2] = torch.sin(position * freq * div_term)
            pe[:, start+1:end:2] = torch.cos(position * freq * div_term)

        return pe.unsqueeze(0)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor,
                freq_features: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (B, seq_len, d_model) 输入嵌入
            freq_features: (B, seq_len, 128) 频率特征（音频mel/视觉频谱），可选

        Returns:
            {
                "frequency_encoding": 频率编码 (B, seq_len, d_model),
                "head_freq_masks": 每个头的频率掩码 (num_heads, d_model),
                "enhanced_x": 频率增强后的输入,
            }
        """
        B, seq_len, _ = x.shape
        device = x.device

        # 频率位置编码
        freq_pos = self.freq_pos_encoding[:, :seq_len, :].to(device)

        # 频率特征通道（如果提供）
        freq_channel = torch.zeros_like(x)
        if freq_features is not None:
            freq_channel = self.freq_channel_proj(freq_features)

        # 组合频率编码
        frequency_encoding = freq_pos + freq_channel * 0.1

        # 多头频率掩码
        head_freq_masks = []
        for i in range(self.num_heads):
            band_name, center_freq = self.HEAD_FREQ_BANDS[i % len(self.HEAD_FREQ_BANDS)]
            # 基于中心频率的调制
            mask = torch.sigmoid(self.head_freq_modulators[i]) * (center_freq / 100.0)
            head_freq_masks.append(mask)
        head_freq_masks = torch.stack(head_freq_masks)  # (num_heads, d_model)

        # 频率增强输入
        # [P152优化] 权重从0.1提升到0.3，增强频率编码的梯度流动
        enhanced_x = x + frequency_encoding * 0.3

        return {
            "frequency_encoding": frequency_encoding,
            "head_freq_masks": head_freq_masks,
            "enhanced_x": enhanced_x,
        }


class FreqProbEnhancedFourHead(nn.Module):
    """频率-概率增强的四头Transformer

    架构：
      输入: token_embedding + frequency_encoding + probability_encoding
        ↓
      四头注意力 (Q + K + V + I)
        - Q/K/V: 标准注意力
        - I头: 意图 + 概率调制 + 频率门控
        ↓
      输出: logits → probability → frequency → spikes

    频率编码和概率编码是架构补充，不替代Transformer的序列建模。
    """

    def __init__(self, d_model: int = 512, d_k: int = 64, num_heads: int = 8,
                 vocab_size: int = 2048, dropout: float = 0.1,
                 intent_mode: Optional[str] = None):
        """[P438] intent_mode：意图 Transformer（曾用名"四头Transformer"）意图形态。
        condition=条件注入（标准形态，实测选型）| midline=概率中线（已弃用，仅回溯）。
        未传入时从 unified_training 配置读取；配置不可得时默认 condition（[P438] 选型定案）。
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.vocab_size = vocab_size
        if intent_mode is None:
            intent_mode = self._resolve_intent_mode()
        self.intent_mode = intent_mode

        # 基础意图注意力（委托给项目已有的ModularAttention）
        self._init_base_attention(d_model, d_k, num_heads, dropout)

        # [P462 修复] P438 改造时以下属性初始化被缩进进 _resolve_intent_mode
        # 的 return 之后成为死代码（永不执行），导致 freq_encoding/prob_encoding/
        # output_proj/fp_encoder 等缺失 → forward 时 AttributeError → 训练步 loss
        # 为 None → 运行时持续学习与神经激活采集无法进行。已移回 __init__。
        # 概率编码层
        self.prob_encoding = ProbabilityEncoding(d_model, vocab_size)

        # 频率编码层
        self.freq_encoding = FrequencyEncoding(d_model, num_heads=num_heads)

        # I头概率-频率调制（意图头增强）
        self.intent_prob_mod = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )

        # 输出投影
        self.output_proj = nn.Linear(d_model, vocab_size)

        # 输出概率门控（d_model→vocab_size，用于调制logits）
        self.output_prob_gate = nn.Sequential(
            nn.Linear(d_model, vocab_size),
            nn.Sigmoid(),
        )

        # 频率-概率编码器（用于输出层的spike生成）
        self.fp_encoder = FrequencyProbabilityEncoder(
            n_neurons=vocab_size, f_max=100.0, duration_ms=1000
        )

    def _resolve_intent_mode(self) -> str:
        """从 unified_training 配置读取意图形态（P327 配置路由）；读不到降级 condition。"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("unified_training")
            mode = (cfg.get("four_head") or {}).get("intent_mode", "condition")
            return mode if mode in ("condition", "midline") else "condition"
        except Exception as e:
            _logger.warning("_resolve_intent_mode 执行失败: %s", e)
            return "condition"

    def _init_base_attention(self, d_model, d_k, num_heads, dropout):
        """初始化意图 Transformer 基础注意力（[P438] 形态由配置决定）"""
        try:
            from common.L4_1_models.transformer.variants.modular_attention import (
                ModularAttention, AttentionVariant
            )
            # [P438] 选型定案：条件注入为意图 Transformer 标准形态；
            # 概率中线（midline）实测意图参数死（intent_gain/topo_weight 梯度=0）+ 预训练路径 PPL 恶化 1.37x，弃用。
            # 旧实现硬编码 intent_from_midline=True（[P152优化]）——按 P363 配置化，形态由 unified_training.four_head.intent_mode 决定。
            use_midline = (self.intent_mode == "midline")
            self.base_attention = ModularAttention(
                d_model=d_model, d_k=d_k, num_heads=num_heads,
                dropout=dropout, variant=AttentionVariant.FOUR_HEAD,
                use_flash=False,
                intent_from_midline=use_midline,     # [P438] 默认 False（概率中线已弃用）
                intent_from_condition=not use_midline,  # [P438] 默认 True（条件注入标准形态）
            )
            self._base_type = "modular"
        except Exception as e:
            # 降级：标准多头注意力
            self.base_attention = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=num_heads,
                dropout=dropout, batch_first=True,
            )
            self._base_type = "standard"

    def forward(self, x: torch.Tensor,
                freq_features: Optional[torch.Tensor] = None,
                consciousness_state: Optional[torch.Tensor] = None,
                **kwargs) -> Dict[str, Any]:
        """
        Args:
            x: (B, seq_len, d_model) 输入嵌入
            freq_features: (B, seq_len, 128) 频率特征，可选
            consciousness_state: (B, d_model) 认知意识状态（I头输入）

        Returns:
            {
                "output": 输出logits (B, seq_len, vocab_size),
                "probabilities": 概率分布,
                "firing_rates": 发放频率,
                "frequency_encoding": 频率编码,
                "prob_gate": 概率门控,
                "attention_info": 注意力信息,
            }
        """
        B, seq_len, _ = x.shape

        # 1. 频率编码增强输入
        freq_result = self.freq_encoding(x, freq_features)
        enhanced_x = freq_result["enhanced_x"]

        # 2. 基础四头注意力
        if self._base_type == "modular":
            attn_kwargs = {}
            if consciousness_state is not None:
                attn_kwargs["consciousness_state"] = consciousness_state
            attn_out = self.base_attention(enhanced_x, **attn_kwargs)
            if isinstance(attn_out, tuple):
                attn_output, attn_info = attn_out
            else:
                attn_output = attn_out.output if hasattr(attn_out, 'output') else attn_out
                attn_info = {}
        else:
            attn_output, _ = self.base_attention(
                enhanced_x, enhanced_x, enhanced_x
            )
            attn_info = {}

        # 2.5 [P152优化] 频率掩码调制注意力输出，让freq_encoding参数获得梯度
        # head_freq_masks: (num_heads, d_model) → 均值 → (d_model,) → 广播调制
        head_freq_masks = freq_result.get("head_freq_masks")
        if head_freq_masks is not None:
            freq_mod = head_freq_masks.mean(dim=0)  # (d_model,)
            attn_output = attn_output * (1.0 + freq_mod.unsqueeze(0).unsqueeze(0) * 0.2)

        # 3. I头概率-频率调制（意图头增强）
        if consciousness_state is not None:
            # 拼接注意力输出和意识状态
            combined = torch.cat([
                attn_output,
                consciousness_state.unsqueeze(1).expand(-1, seq_len, -1)
            ], dim=-1)
            intent_mod = self.intent_prob_mod(combined)
            attn_output = attn_output * (1.0 + intent_mod * 0.3)

        # 4. 输出logits
        logits = self.output_proj(attn_output)  # (B, seq_len, vocab_size)

        # 5. 概率编码（概率是频率的起点）
        prob_result = self.prob_encoding(logits)

        # 6. 输出概率门控（d_model→vocab_size）
        output_gate = self.output_prob_gate(attn_output)
        # [P152优化] 将prob_gate_vocab融入gated_logits，让prob_encoding参数获得梯度
        prob_gate_vocab = prob_result.get("prob_gate_vocab", torch.zeros_like(logits))
        prob_mod = prob_result["probabilities"]  # (B, seq_len, vocab_size)
        gated_logits = logits * (1.0 + output_gate * 0.1) + prob_mod * 0.1 + prob_gate_vocab * 0.2

        return {
            "output": gated_logits,
            "hidden_state": attn_output,  # (B, seq_len, d_model) 隐藏态，供下游状态门控和lm_head使用
            "probabilities": prob_result["probabilities"],
            "firing_rates": prob_result["firing_rates"],
            "frequency_encoding": freq_result["frequency_encoding"],
            "prob_gate": prob_result["prob_gate"],
            "head_freq_masks": freq_result["head_freq_masks"],
            "attention_info": attn_info,
        }

    def generate_spikes(self, logits: torch.Tensor) -> Dict[str, Any]:
        """输出层：logits → probability → frequency → spikes

        实现"概率是频率的起点，频率是概率的确定"的完整链路。
        """
        with torch.no_grad():
            prob_result = self.prob_encoding(logits)
            probs = prob_result["probabilities"][0, -1].cpu().numpy()  # 最后一个token

            # 概率→频率→脉冲（用FrequencyProbabilityEncoder）
            fp_result = self.fp_encoder.encode_semantic_to_spikes(
                probs, band="theta"
            )

            return {
                "probabilities": probs,
                "firing_rates": fp_result["frequencies"],
                "spike_train": fp_result["spike_train"],
                "band": fp_result["band"],
                "active_neurons": fp_result["active_neurons"],
            }

    def get_status(self) -> Dict[str, Any]:
        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "vocab_size": self.vocab_size,
            "base_attention": self._base_type,
            "probability_encoding": True,
            "frequency_encoding": True,
            "neural_bands": list(NEURAL_BANDS.keys()),
            "head_freq_bands": [b[0] for b in FrequencyEncoding.HEAD_FREQ_BANDS],
        }


__all__ = [
    "FreqProbEnhancedFourHead",
    "ProbabilityEncoding",
    "FrequencyEncoding",
]
