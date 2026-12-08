#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
Hermes风格Transformer架构
基于Meta Llama和Hermes的核心设计理念优化
基础组件已拆分到 transformer_base.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict

from ..components import RMSNorm, HermesRoPE, SwiGLU


class GroupedQueryAttention(nn.Module):
    """GQA分组查询注意力 - Hermes核心优化"""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: Optional[int] = None,
                 dropout: float = 0.0, max_seq_len: int = 8192):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        self.rope = HermesRoPE(self.head_dim, max_seq_len)
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.q_proj.weight, std=self.dim ** -0.5)
        nn.init.normal_(self.k_proj.weight, std=self.dim ** -0.5)
        nn.init.normal_(self.v_proj.weight, std=self.dim ** -0.5)
        nn.init.normal_(self.o_proj.weight, std=self.dim ** -0.5)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                is_causal: bool = True, instruction_embedding: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rope(seq_len, x.device)
        q, k = self.rope.apply_rotary(q, cos, sin), self.rope.apply_rotary(k, cos, sin)
        if self.n_heads != self.n_kv_heads:
            k, v = k.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1), v.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
        if self.flash:
            attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0, is_causal=is_causal)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if is_causal:
                causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).bool()
                scores = scores.masked_fill(~causal_mask, float('-inf'))
            if mask is not None:
                scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))
            attn_probs = F.dropout(F.softmax(scores, dim=-1), p=self.dropout, training=self.training)
            attn_output = torch.matmul(attn_probs, v)
        return self.o_proj(attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dim))


class InstructionAwareAttention(GroupedQueryAttention):
    """指令感知注意力机制 - 增强指令跟随能力"""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: Optional[int] = None,
                 dropout: float = 0.0, max_seq_len: int = 8192, instruction_weight: float = 0.1):
        super().__init__(dim, n_heads, n_kv_heads, dropout, max_seq_len)
        self.instruction_weight = instruction_weight
        self.instruction_gate = nn.Linear(dim, 1)
        self.instruction_norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                is_causal: bool = True, instruction_embedding: Optional[torch.Tensor] = None) -> torch.Tensor:
        if instruction_embedding is not None:
            gate = torch.sigmoid(self.instruction_gate(self.instruction_norm(instruction_embedding)))
            instruction_broadcast = instruction_embedding.repeat(1, x.shape[1], 1)
            x = x + self.instruction_weight * gate * instruction_broadcast
        return super().forward(x, mask, is_causal)


class CrossAttention(nn.Module):
    """跨注意力 — Decoder 融合 Encoder 输出（P223 非对称 Encoder-Decoder 接线）

    Q 来自 decoder 隐状态，K/V 来自 encoder_output。
    无 RoPE（encoder 已编码位置信息），is_causal=False（可看完整编码序列）。
    o_proj 零初始化 → 初始残差恒等，不破坏 decoder 已有自回归能力，
    训练时 cross-attn 逐渐学习融合 encoder 信息。
    """

    def __init__(self, dim: int, n_heads: int, n_kv_heads: Optional[int] = None,
                 dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        # 零初始化输出投影 → 初始 cross-attn 输出为 0，残差恒等
        nn.init.zeros_(self.o_proj.weight)

    def forward(self, x: torch.Tensor, context: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, S, _ = x.shape
        _, S_ctx, _ = context.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(context).view(B, S_ctx, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(context).view(B, S_ctx, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_heads != self.n_kv_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if hasattr(F, "scaled_dot_product_attention"):
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0, is_causal=False)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if mask is not None:
                scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float("-inf"))
            attn_out = torch.matmul(F.softmax(scores, dim=-1), v)
        return self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, S, self.dim))

class HermesTransformerBlock(nn.Module):
    """Hermes Transformer块"""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: Optional[int] = None,
                 mlp_ratio: float = 4.0, dropout: float = 0.0, max_seq_len: int = 8192):
        super().__init__()
        self.attention = GroupedQueryAttention(dim, n_heads, n_kv_heads, dropout, max_seq_len)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = SwiGLU(dim, hidden_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                is_causal: bool = True, instruction_embedding: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), mask, is_causal, instruction_embedding)
        x = x + self.mlp(self.norm2(x))
        return x

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：将向量输入转为序列，进行 transformer block 自监督训练。"""
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        D = sensory.shape[-1]

        # 获取 block 的 dim
        dim = getattr(self, 'dim', None)
        if dim is None:
            # 从 attention 的 q_proj 推断
            if hasattr(self.attention, 'q_proj'):
                dim = self.attention.q_proj.in_features
            else:
                dim = 256

        # 将输入向量重塑为序列 [B, seq_len, dim]
        seq_len = max(4, D // dim) if dim > 0 else 4
        if D >= dim * seq_len and dim > 0:
            x = sensory[:, :dim * seq_len].reshape(B, seq_len, dim)
        else:
            pad = torch.zeros(B, seq_len, dim, device=device)
            use_dim = min(dim, D) if dim > 0 else D
            for i in range(seq_len):
                if i * use_dim + use_dim <= D:
                    pad[:, i, :use_dim] = sensory[:, i * use_dim:(i + 1) * use_dim]
            x = pad

        # 前向传播（非因果，用于双向编码）
        output = self.forward(x, is_causal=False)

        # 重建损失：输出应接近输入（残差连接后应该接近）
        recon_loss = torch.nn.functional.mse_loss(output, x) * 0.1

        total_loss = recon_loss
        total_loss.backward()

        metrics = {
            "recon_loss": float(recon_loss.item()),
            "output_norm": float(torch.norm(output).item()),
            "pipeline": "hermes_transformer_block",
        }
        return metrics


class HermesTransformer(nn.Module):
    """完整的Hermes Transformer模型"""

    def __init__(self, num_tokens: int, dim: int, n_heads: int, n_layers: int,
                 n_kv_heads: Optional[int] = None, mlp_ratio: float = 4.0,
                 dropout: float = 0.0, max_seq_len: int = 8192):
        super().__init__()
        self.embedding = nn.Embedding(num_tokens, dim)
        self.blocks = nn.ModuleList([
            HermesTransformerBlock(dim, n_heads, n_kv_heads, mlp_ratio, dropout, max_seq_len)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, num_tokens, bias=False)
        # [P213-R3] 记录结构参数（供 SIOF 增长与优化器重建检测）
        self.n_layers = n_layers
        self._param_version = 0

    def grow_n_layers(self, new_layers: int) -> Dict[str, int]:
        """[P213-R3] SIOF 增长：追加 Transformer block 层。

        安全策略：只增不减；新增 block 零初始化（残差前向恒等），
        旧 block 权重逐层保留，不破坏已有语言能力。
        """
        if new_layers <= self.n_layers:
            return {"status": "noop", "old": self.n_layers, "new": self.n_layers}
        first = self.blocks[0]
        old = self.n_layers
        for _ in range(old, new_layers):
            new_block = HermesTransformerBlock(
                first.attention.q_proj.in_features,  # dim
                first.attention.n_heads,
                first.attention.n_kv_heads,
                first.mlp.w1.out_features / first.attention.q_proj.in_features,  # mlp_ratio
                0.0,  # dropout 新层从 0 起
                first.attention.rope.max_seq_len if hasattr(first.attention, "rope") else 8192,
            )
            # 零初始化新层（残差恒等，不干扰旧能力）
            for p in new_block.parameters():
                nn.init.zeros_(p)
            self.blocks.append(new_block)
        self.n_layers = new_layers
        self._param_version += 1
        return {"status": "grown", "old": old, "new": new_layers}

    def get_param_version(self) -> int:
        """[P213-R1] 参数版本号：结构增长后自增，供装配方重建优化器。"""
        return int(getattr(self, "_param_version", 0))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                instruction_embedding: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x, mask, instruction_embedding=instruction_embedding)
        return self.output(self.norm(x))

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:
        """自监督训练步骤：用随机 token 序列进行自回归语言建模。"""
        self.train()
        device = next(self.parameters()).device

        # 获取词汇表大小
        num_tokens = getattr(self, 'num_tokens', None)
        if num_tokens is None:
            num_tokens = self.embedding.num_embeddings

        # 生成随机 token 序列作为输入
        seq_len = 16
        batch_size = 2
        input_ids = torch.randint(0, num_tokens, (batch_size, seq_len), device=device)

        # 前向传播
        logits = self.forward(input_ids)

        # 自回归损失：预测下一个 token
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()

        loss_fct = nn.CrossEntropyLoss()
        lm_loss = loss_fct(
            shift_logits.view(-1, num_tokens),
            shift_labels.view(-1)
        ) * 0.01  # 缩小损失权重，避免主导其他模块

        total_loss = lm_loss
        total_loss.backward()

        metrics = {
            "lm_loss": float(lm_loss.item()),
            "perplexity": float(torch.exp(lm_loss).item()),
            "pipeline": "hermes_transformer",
        }
        return metrics


class HermesEncoder(nn.Module):
    """Hermes编码器

    [P223] 对齐 DeepSeek V4.1-Flash 的 Causal-Encoder 魔改：
    传统 Seq2Seq 双向 Encoder 因未来 token 影响过去而无法前缀缓存；
    本项目默认启用 Causal Masking（信息严格从左向右），使编码阶段
    与解码阶段因果链一致，前缀 KV Cache 可跨轮次复用、增量保存。
    `causal_mask=False` 可回退传统双向编码。
    """

    def __init__(self, num_tokens: int, dim: int, n_heads: int, n_layers: int,
                 n_kv_heads: Optional[int] = None, dropout: float = 0.0,
                 max_seq_len: int = 8192, causal_mask: bool = True):
        super().__init__()
        self.embedding = nn.Embedding(num_tokens, dim)
        self.blocks = nn.ModuleList([
            HermesTransformerBlock(dim, n_heads, n_kv_heads, 4.0, dropout, max_seq_len)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        # [P223] Causal 掩码开关（默认 True 对齐 DeepSeek V4.1）
        self.causal_mask = causal_mask

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x, mask, is_causal=self.causal_mask)
        return self.norm(x)


class HermesDecoder(nn.Module):
    """Hermes解码器"""

    def __init__(self, num_tokens: int, dim: int, n_heads: int, n_layers: int,
                 n_kv_heads: Optional[int] = None, mlp_ratio: float = 4.0,
                 dropout: float = 0.0, max_seq_len: int = 8192, cross_attention: bool = True):
        super().__init__()
        self.embedding = nn.Embedding(num_tokens, dim)
        self.blocks = nn.ModuleList([
            HermesTransformerBlock(dim, n_heads, n_kv_heads, mlp_ratio, dropout, max_seq_len)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, num_tokens, bias=False)
        self.cross_attention = cross_attention
        # [P223] 非对称 Encoder-Decoder 接线：每层一个 cross-attn + norm
        # cross_attention=False 时不创建，保持纯自回归向后兼容
        if cross_attention:
            self.cross_norms = nn.ModuleList([RMSNorm(dim) for _ in range(n_layers)])
            self.cross_atts = nn.ModuleList([
                CrossAttention(dim, n_heads, n_kv_heads, dropout) for _ in range(n_layers)
            ])

    def forward(self, x: torch.Tensor, encoder_output: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embedding(x)
        for i, block in enumerate(self.blocks):
            x = block(x, mask, is_causal=True)
            # [P223] cross-attn 融合 encoder 输出（残差连接，o_proj 零初始 → 初始恒等）
            if self.cross_attention and encoder_output is not None:
                x = x + self.cross_atts[i](self.cross_norms[i](x), encoder_output)
        return self.output(self.norm(x))


__all__ = ['RMSNorm', 'HermesRoPE', 'SwiGLU', 'GroupedQueryAttention',
           'InstructionAwareAttention', 'CrossAttention', 'HermesTransformerBlock',
           'HermesTransformer', 'HermesEncoder', 'HermesDecoder']




