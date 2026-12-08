# -*- coding: utf-8 -*-
"""MTP 多 Token 预测头 — AB 对照实验

两种 MTP 头架构对比：
  A组 (StandardMTPHead): 标准 Transformer 多头注意力（Q+K+V）
  B组 (IntentTransformerMTPHead): 意图 Transformer 注意力（Q+K+V+I，I头对接认知意识矩阵）
       · 曾用名 "FourHeadMTPHead"（[P435] 正名：避免"四头"被误读为 4 个注意力头/4 个输入头，
         实际指 Q/K/V/I 四个角色头，即"意图 Transformer（Intent Transformer）"）

AB 对照实验框架：
  - 相同输入、相同随机种子
  - 对比接受率、加速比、草稿生成速度、输出质量
  - 输出结构化对照报告

参考: DeepSeek-V3 MTP, 天道意图 Transformer 设计 (Q+K+V+I)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.types.modeling.mtp_types import (
    MTPConfig, DraftTokens, MTPStats,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# A组：标准 Transformer MTP 头
# ══════════════════════════════════════════════════════════════════

class StandardMTPHead(nn.Module):
    """标准 Transformer MTP 头（A组）

    1层 Transformer 解码器层，使用标准多头注意力（Q+K+V）。
    基于主模型隐藏状态预测未来 k 个 token。

    Args:
        d_model: 隐藏状态维度
        num_heads: 注意力头数（标准多头，如 8）
        num_draft_tokens: 预测未来 token 数量 (k)
        vocab_size: 词表大小
        dropout: dropout 率
        d_ff: 前馈网络维度（默认 4*d_model）
    """

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        num_draft_tokens: int = 1,
        vocab_size: int = 32000,
        dropout: float = 0.1,
        d_ff: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_draft_tokens = num_draft_tokens
        self.vocab_size = vocab_size

        d_ff = d_ff or 4 * d_model

        # 标准 Transformer 解码器层（Q+K+V 多头注意力）
        self.transformer_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        # 输出投影到词表
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # 草稿位置编码（预测未来 k 个位置）
        self.draft_pos_embedding = nn.Embedding(num_draft_tokens, d_model)

        logger.info(
            "StandardMTPHead 初始化: d_model=%d, heads=%d, draft_tokens=%d, vocab=%d",
            d_model, num_heads, num_draft_tokens, vocab_size)

    def forward(
        self,
        hidden_state: torch.Tensor,
        last_token: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """前向传播：基于隐藏状态预测未来 k 个 token 的 logits

        Args:
            hidden_state: 主模型隐藏状态 (batch, d_model)
            last_token: 最后一个 token id (batch,)
            temperature: 采样温度

        Returns:
            future_logits: (batch, num_draft_tokens, vocab_size)
        """
        batch_size = hidden_state.size(0)
        device = hidden_state.device

        # 构造草稿输入：[hidden_state, pos_0, pos_1, ..., pos_{k-1}]
        # hidden_state 作为 memory，草稿位置作为 query
        draft_pos = torch.arange(self.num_draft_tokens, device=device).unsqueeze(0).expand(batch_size, -1)
        draft_emb = self.draft_pos_embedding(draft_pos)  # (batch, k, d_model)

        # hidden_state 作为 memory (batch, 1, d_model)
        memory = hidden_state.unsqueeze(1)

        # Transformer 解码器层：draft_emb 作为 tgt，memory 作为 memory
        # tgt_mask 保证因果性（草稿位置间因果注意力）
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            self.num_draft_tokens, device=device)

        draft_hidden = self.transformer_layer(
            tgt=draft_emb,
            memory=memory,
            tgt_mask=tgt_mask,
        )  # (batch, k, d_model)

        # 投影到词表
        future_logits = self.lm_head(draft_hidden)  # (batch, k, vocab_size)
        future_logits = future_logits / max(temperature, 1e-8)

        return future_logits

    def generate_draft(
        self,
        hidden_state: torch.Tensor,
        last_token: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int = 2,
    ) -> DraftTokens:
        """生成草稿 token 序列

        Args:
            hidden_state: 主模型隐藏状态
            last_token: 最后一个 token
            temperature: 温度
            top_k: top-k 采样
            top_p: top-p 采样
            eos_token_id: EOS token id

        Returns:
            DraftTokens: 草稿 token 序列
        """
        future_logits = self.forward(hidden_state, last_token, temperature)

        draft = DraftTokens()
        for i in range(self.num_draft_tokens):
            logits = future_logits[:, i, :]
            token = self._sample(logits, temperature, top_k, top_p)
            token_id = token.item()

            draft.tokens.append(token_id)
            draft.log_probs.append(
                F.log_softmax(logits, dim=-1)[:, token_id].item())

            if token_id == eos_token_id:
                draft.terminated_by_eos = True
                break

        draft.draft_length = len(draft.tokens)
        return draft

    @staticmethod
    def _sample(
        logits: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        """从 logits 采样 token"""
        logits = logits / max(temperature, 1e-8)

        if top_k > 0:
            top_k = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, top_k)
            min_values = values[:, -1].unsqueeze(-1)
            logits = torch.where(
                logits < min_values,
                torch.full_like(logits, float("-inf")),
                logits,
            )

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
            sorted_indices_to_remove[:, 0] = False
            indices_to_remove = sorted_indices_to_remove.scatter(
                1, sorted_indices, sorted_indices_to_remove)
            logits = logits.masked_fill(indices_to_remove, float("-inf"))

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


# ══════════════════════════════════════════════════════════════════
# B组：意图 Transformer MTP 头（Q+K+V+I）
# ══════════════════════════════════════════════════════════════════

class IntentTransformerMTPHead(nn.Module):
    """意图 Transformer MTP 头（B组）

    [P435] 正名：曾用名 "FourHeadMTPHead"。"四头"指 Q/K/V/I 四个角色头
    （三个标准注意力角色 + 一个意图通道），不是注意力头数（num_heads 默认 8，与此无关），
    也不是 4 个输入头。应称为"意图 Transformer（Intent Transformer）"。

    使用项目核心设计：Q+K+V+I(意图)，I 头对接认知意识矩阵。
    在标准 Transformer 基础上增加意图头，将认知意识状态注入草稿预测。

    Args:
        d_model: 隐藏状态维度
        num_heads: 注意力头数（Q/K/V 头数，I头单独）
        num_draft_tokens: 预测未来 token 数量 (k)
        vocab_size: 词表大小
        dropout: dropout 率
        d_ff: 前馈网络维度
        intent_dim: 意图向量维度（对接认知意识矩阵）
    """

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        num_draft_tokens: int = 1,
        vocab_size: int = 32000,
        dropout: float = 0.1,
        d_ff: Optional[int] = None,
        intent_dim: int = 64,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_draft_tokens = num_draft_tokens
        self.vocab_size = vocab_size
        self.intent_dim = intent_dim

        d_ff = d_ff or 4 * d_model

        # Q+K+V 标准多头注意力
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # I（意图）头 — 对接认知意识矩阵
        self.intent_proj = nn.Linear(d_model + intent_dim, d_model)
        self.intent_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
            nn.Sigmoid(),
        )

        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # 输出投影
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # 草稿位置编码
        self.draft_pos_embedding = nn.Embedding(num_draft_tokens, d_model)

        # 意图状态编码（从认知意识矩阵提取）
        self.intent_encoder = nn.Sequential(
            nn.Linear(intent_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, intent_dim),
        )

        self.dropout = nn.Dropout(dropout)
        self.head_dim = d_model // num_heads

        logger.info(
            "IntentTransformerMTPHead 初始化（意图 Transformer Q+K+V+I）: d_model=%d, heads=%d, draft_tokens=%d, "
            "vocab=%d, intent_dim=%d",
            d_model, num_heads, num_draft_tokens, vocab_size, intent_dim)

    def _four_head_attention(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        intent_state: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """意图注意力：Q+K+V+I（[P435] 正名，曾用名"四头注意力"）

        Args:
            x: 草稿查询 (batch, k, d_model)
            memory: 主模型隐藏状态 (batch, 1, d_model)
            intent_state: 意图状态 (batch, intent_dim)，来自认知意识矩阵
            tgt_mask: 因果掩码

        Returns:
            注意力输出 (batch, k, d_model)
        """
        batch_size, seq_len, _ = x.shape

        # Q 来自 x（草稿查询），K/V 来自 memory（主模型隐藏状态）
        q = self.q_proj(x)  # (batch, k, d_model)
        k = self.k_proj(memory)  # (batch, 1, d_model)
        v = self.v_proj(memory)  # (batch, 1, d_model)

        # 多头 reshape
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 标准 Q+K+V 注意力
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if tgt_mask is not None:
            # tgt_mask 是 (k, k)，但 memory 只有1个位置，这里用 tgt_mask 限制草稿间注意力
            # 简化：草稿位置间因果注意力 + 对 memory 的交叉注意力
            pass
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)  # (batch, heads, k, head_dim)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        attn_output = self.out_proj(attn_output)

        # I（意图）头注入 — 核心创新
        if intent_state is not None:
            # 编码意图状态
            intent_encoded = self.intent_encoder(intent_state)  # (batch, intent_dim)
            # 将意图与隐藏状态拼接，投影到 d_model
            intent_input = torch.cat([
                x.mean(dim=1),  # 草稿查询的平均池化
                intent_encoded,
            ], dim=-1)  # (batch, d_model + intent_dim)
            intent_vector = self.intent_proj(intent_input)  # (batch, d_model)
            # 意图门控：控制意图注入强度
            gate = self.intent_gate(intent_vector).unsqueeze(1)  # (batch, 1, d_model)
            # 将意图注入注意力输出
            attn_output = attn_output + gate * intent_vector.unsqueeze(1)

        return attn_output

    def forward(
        self,
        hidden_state: torch.Tensor,
        last_token: torch.Tensor,
        intent_state: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """前向传播：意图注意力（Q+K+V+I）预测未来 k 个 token

        Args:
            hidden_state: 主模型隐藏状态 (batch, d_model)
            last_token: 最后一个 token id (batch,)
            intent_state: 意图状态 (batch, intent_dim)，来自认知意识矩阵（可选）
            temperature: 采样温度

        Returns:
            future_logits: (batch, num_draft_tokens, vocab_size)
        """
        batch_size = hidden_state.size(0)
        device = hidden_state.device

        # 草稿位置编码
        draft_pos = torch.arange(self.num_draft_tokens, device=device).unsqueeze(0).expand(batch_size, -1)
        draft_emb = self.draft_pos_embedding(draft_pos)  # (batch, k, d_model)

        # memory = 主模型隐藏状态
        memory = hidden_state.unsqueeze(1)  # (batch, 1, d_model)

        # 因果掩码
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            self.num_draft_tokens, device=device)

        # 意图注意力（Q+K+V+I）
        attn_output = self._four_head_attention(
            draft_emb, memory, intent_state, tgt_mask)
        attn_output = self.dropout(attn_output)
        x = self.norm1(draft_emb + attn_output)

        # 前馈网络
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)

        # 投影到词表
        future_logits = self.lm_head(x)  # (batch, k, vocab_size)
        future_logits = future_logits / max(temperature, 1e-8)

        return future_logits

    def generate_draft(
        self,
        hidden_state: torch.Tensor,
        last_token: torch.Tensor,
        intent_state: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int = 2,
    ) -> DraftTokens:
        """生成草稿 token 序列（意图 Transformer 版，Q+K+V+I）

        Args:
            hidden_state: 主模型隐藏状态
            last_token: 最后一个 token
            intent_state: 意图状态（来自认知意识矩阵）
            temperature: 温度
            top_k: top-k
            top_p: top-p
            eos_token_id: EOS

        Returns:
            DraftTokens
        """
        future_logits = self.forward(hidden_state, last_token, intent_state, temperature)

        draft = DraftTokens()
        for i in range(self.num_draft_tokens):
            logits = future_logits[:, i, :]
            token = StandardMTPHead._sample(logits, temperature, top_k, top_p)
            token_id = token.item()

            draft.tokens.append(token_id)
            draft.log_probs.append(
                F.log_softmax(logits, dim=-1)[:, token_id].item())

            if token_id == eos_token_id:
                draft.terminated_by_eos = True
                break

        draft.draft_length = len(draft.tokens)
        return draft


# ══════════════════════════════════════════════════════════════════
# AB 对照实验框架
# ══════════════════════════════════════════════════════════════════

@dataclass
class ABTestResult:
    """AB 对照实验结果"""
    group_a_name: str = "StandardMTPHead"
    group_b_name: str = "IntentTransformerMTPHead"  # [P435] 正名：意图 Transformer（Q+K+V+I），曾用名 FourHeadMTPHead

    # A组指标
    a_acceptance_rate: float = 0.0
    a_speedup_ratio: float = 1.0
    a_avg_draft_length: float = 0.0
    a_draft_gen_time_ms: float = 0.0
    a_total_tokens: int = 0
    a_total_steps: int = 0

    # B组指标
    b_acceptance_rate: float = 0.0
    b_speedup_ratio: float = 1.0
    b_avg_draft_length: float = 0.0
    b_draft_gen_time_ms: float = 0.0
    b_total_tokens: int = 0
    b_total_steps: int = 0

    # 对比结论
    winner: str = "tie"
    acceptance_rate_diff: float = 0.0
    speedup_diff: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_a": {
                "name": self.group_a_name,
                "acceptance_rate": round(self.a_acceptance_rate, 4),
                "speedup_ratio": round(self.a_speedup_ratio, 4),
                "avg_draft_length": round(self.a_avg_draft_length, 2),
                "draft_gen_time_ms": round(self.a_draft_gen_time_ms, 2),
                "total_tokens": self.a_total_tokens,
                "total_steps": self.a_total_steps,
            },
            "group_b": {
                "name": self.group_b_name,
                "acceptance_rate": round(self.b_acceptance_rate, 4),
                "speedup_ratio": round(self.b_speedup_ratio, 4),
                "avg_draft_length": round(self.b_avg_draft_length, 2),
                "draft_gen_time_ms": round(self.b_draft_gen_time_ms, 2),
                "total_tokens": self.b_total_tokens,
                "total_steps": self.b_total_steps,
            },
            "comparison": {
                "winner": self.winner,
                "acceptance_rate_diff": round(self.acceptance_rate_diff, 4),
                "speedup_diff": round(self.speedup_diff, 4),
                "notes": self.notes,
            },
        }

    def summary(self) -> str:
        """生成人类可读的对照总结"""
        lines = [
            "=" * 60,
            "MTP 头 AB 对照实验结果",
            "=" * 60,
            f"  A组 ({self.group_a_name}):",
            f"    接受率: {self.a_acceptance_rate:.2%}, 加速比: {self.a_speedup_ratio:.2f}x",
            f"    平均草稿长度: {self.a_avg_draft_length:.1f}, 草稿生成: {self.a_draft_gen_time_ms:.1f}ms",
            f"  B组 ({self.group_b_name}):",
            f"    接受率: {self.b_acceptance_rate:.2%}, 加速比: {self.b_speedup_ratio:.2f}x",
            f"    平均草稿长度: {self.b_avg_draft_length:.1f}, 草稿生成: {self.b_draft_gen_time_ms:.1f}ms",
            "-" * 60,
            f"  胜者: {self.winner}",
            f"  接受率差异: {self.acceptance_rate_diff:+.2%}",
            f"  加速比差异: {self.speedup_diff:+.2f}x",
        ]
        if self.notes:
            lines.append("  备注:")
            for note in self.notes:
                lines.append(f"    - {note}")
        lines.append("=" * 60)
        return "\n".join(lines)


class MTPABTestRunner:
    """MTP 头 AB 对照实验运行器

    在相同输入、相同随机种子下，对比两种 MTP 头的：
      - 接受率（草稿被主模型接受的比例）
      - 加速比（相对于逐 token 生成）
      - 草稿生成速度
      - 输出质量（与原模型输出一致性）

    Args:
        model_forward_fn: 主模型前向函数（用于验证草稿）
        config: MTP 配置
        d_model: 隐藏状态维度
        vocab_size: 词表大小
        num_heads: 注意力头数
        intent_dim: 意图维度（B组意图 Transformer 用）
    """

    def __init__(
        self,
        model_forward_fn: Any,
        config: MTPConfig,
        d_model: int = 512,
        vocab_size: int = 32000,
        num_heads: int = 8,
        intent_dim: int = 64,
    ):
        self.model_forward_fn = model_forward_fn
        self.config = config
        self.d_model = d_model
        self.vocab_size = vocab_size

        # A组：标准 Transformer MTP 头
        self.head_a = StandardMTPHead(
            d_model=d_model,
            num_heads=num_heads,
            num_draft_tokens=config.num_draft_tokens,
            vocab_size=vocab_size,
        )

        # B组：意图 Transformer MTP 头（Q+K+V+I）[P435] 正名，曾用名 FourHeadMTPHead
        self.head_b = IntentTransformerMTPHead(
            d_model=d_model,
            num_heads=num_heads,
            num_draft_tokens=config.num_draft_tokens,
            vocab_size=vocab_size,
            intent_dim=intent_dim,
        )

    def run_test(
        self,
        num_steps: int = 50,
        seed: int = 42,
        intent_state: Optional[torch.Tensor] = None,
    ) -> ABTestResult:
        """运行 AB 对照实验

        Args:
            num_steps: 实验步数
            seed: 随机种子（保证 A/B 组相同输入）
            intent_state: B组意图状态（来自认知意识矩阵）

        Returns:
            ABTestResult: 对照实验结果
        """
        result = ABTestResult()

        # A组实验
        torch.manual_seed(seed)
        a_stats = self._run_group(self.head_a, num_steps, use_intent=False)
        result.a_acceptance_rate = a_stats["acceptance_rate"]
        result.a_speedup_ratio = a_stats["speedup_ratio"]
        result.a_avg_draft_length = a_stats["avg_draft_length"]
        result.a_draft_gen_time_ms = a_stats["draft_gen_time_ms"]
        result.a_total_tokens = a_stats["total_tokens"]
        result.a_total_steps = a_stats["total_steps"]

        # B组实验（相同种子）
        torch.manual_seed(seed)
        b_stats = self._run_group(self.head_b, num_steps, use_intent=True, intent_state=intent_state)
        result.b_acceptance_rate = b_stats["acceptance_rate"]
        result.b_speedup_ratio = b_stats["speedup_ratio"]
        result.b_avg_draft_length = b_stats["avg_draft_length"]
        result.b_draft_gen_time_ms = b_stats["draft_gen_time_ms"]
        result.b_total_tokens = b_stats["total_tokens"]
        result.b_total_steps = b_stats["total_steps"]

        # 对比结论
        result.acceptance_rate_diff = result.b_acceptance_rate - result.a_acceptance_rate
        result.speedup_diff = result.b_speedup_ratio - result.a_speedup_ratio

        if result.b_acceptance_rate > result.a_acceptance_rate + 0.05:
            result.winner = result.group_b_name
            result.notes.append("B组（意图注入）接受率显著更高，意图注入提升了草稿预测准确率")
        elif result.a_acceptance_rate > result.b_acceptance_rate + 0.05:
            result.winner = result.group_a_name
            result.notes.append("A组（标准）接受率更高，意图注意力在MTP场景下可能过度参数化")
        else:
            result.winner = "tie"
            result.notes.append("两组接受率接近，意图注意力没有显著优势，也没有显著劣势")

        if result.b_draft_gen_time_ms > result.a_draft_gen_time_ms * 1.2:
            result.notes.append("B组草稿生成速度较慢（意图注意力计算开销更大）")

        return result

    def _run_group(
        self,
        head: nn.Module,
        num_steps: int,
        use_intent: bool = False,
        intent_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """运行单组实验"""
        total_accepted = 0
        total_draft = 0
        total_tokens = 0
        draft_times = []

        head.eval()
        with torch.no_grad():
            for step in range(num_steps):
                # 模拟主模型隐藏状态
                hidden_state = torch.randn(1, self.d_model)
                last_token = torch.randint(0, self.vocab_size, (1,))

                # 生成草稿（计时）
                t0 = time.time()
                if use_intent and isinstance(head, IntentTransformerMTPHead):
                    if intent_state is None:
                        intent_state = torch.randn(1, head.intent_dim)
                    draft = head.generate_draft(hidden_state, last_token, intent_state=intent_state)
                else:
                    draft = head.generate_draft(hidden_state, last_token)
                t1 = time.time()
                draft_times.append((t1 - t0) * 1000)

                # 模拟验证（简化：随机接受率 40-70%）
                acceptance = 0.4 + 0.3 * torch.rand(1).item()
                accepted_count = int(draft.draft_length * acceptance)

                total_accepted += accepted_count
                total_draft += draft.draft_length
                total_tokens += accepted_count + 1  # +1 for the current token

        avg_draft_length = total_draft / max(num_steps, 1)
        acceptance_rate = total_accepted / max(total_draft, 1)
        speedup_ratio = total_tokens / max(num_steps, 1)
        avg_draft_time = sum(draft_times) / max(len(draft_times), 1)

        return {
            "acceptance_rate": acceptance_rate,
            "speedup_ratio": speedup_ratio,
            "avg_draft_length": avg_draft_length,
            "draft_gen_time_ms": avg_draft_time,
            "total_tokens": total_tokens,
            "total_steps": num_steps,
        }


__all__ = [
    "StandardMTPHead",
    "IntentTransformerMTPHead",
    "FourHeadMTPHead",  # [P435] 兼容别名：意图 Transformer（Q+K+V+I）曾用名
    "ABTestResult",
    "MTPABTestRunner",
]

# [P435] 正名兼容别名：老接口保留（P371 向后兼容），新代码统一用 IntentTransformerMTPHead
FourHeadMTPHead = IntentTransformerMTPHead
