# -*- coding: utf-8 -*-
"""
概念流解码器 Transformer 化（补丁41）— decoder-only（GPT 式），接口与 LSTM 版全兼容

背景：补丁40 实证词表范式已修（BPE 无 OOV + 知识底座归一化），但生成质量仍受
解码器架构约束（ConceptStreamDecoder 为 LSTM 单层 128d）。用户拍板（2026-08-07）：
参照 LLM 成熟构建把解码器骨架升级为 Transformer Decoder；效果好则换，不行则叠层再测。

设计（decoder-only，对齐主流 LLM）：
  - embedding: nn.Embedding(vocab, embed_dim)（知识底座归一化注入走 core 既有逻辑）
  - 条件注入（沿用 LSTM 版 state_projection/state_gate 语义，保留"意识状态调制"通道）：
      emb = embedding(ids) + proj(state).unsqueeze(1) * gate(state).unsqueeze(1)
  - 可学习位置编码 + N 层 nn.TransformerEncoderLayer（因果 mask = GPT decoder-only）
  - lm_head: Linear(embed_dim, vocab)（tied 初始化近似）
  - 接口与 ConceptStreamDecoder 全兼容：forward(input_ids, state_condition, hidden)
    → (logits (B,S,V), (None,None))；generate(...) 自回归
  - 自回归生成：每步全量前向（无 KV cache，CPU 端简单可跑，64 token 序列成本可接受）

硬约束：复用 nn.TransformerEncoderLayer 标准件不重造；L16 不新建训练框架；
配置驱动（unified_training.yaml concept_decoder 段）；L8 降级回退 LSTM。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("ConceptDecoderTF")


class ConceptStreamDecoderTransformer(nn.Module):
    """概念流解码器 Transformer 变体（decoder-only，GPT 式，可叠层）"""

    def __init__(
        self,
        vocab_size: Optional[int] = None,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        state_dim: int = 256,
        num_layers: int = 1,
        num_heads: int = 4,
        pretrained_path: Optional[str] = None,
        protocol_dim: Optional[int] = None,  # [P43-v2] 全局意图协议维度
    ):
        super().__init__()
        if vocab_size is None:
            from common.L1_0_definitions.config.vocab_config import get_vocab_capacity
            vocab_size = get_vocab_capacity()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.num_layers = max(1, int(num_layers))
        self.num_heads = num_heads
        self.protocol_dim = protocol_dim

        # 输入侧
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(1024, embed_dim)  # 可学习位置编码（上限 1024）

        # 意识状态条件注入（对齐 LSTM 版：proj 提供内容、gate 提供调制强度）
        self.state_projection = nn.Linear(state_dim, embed_dim)
        self.state_gate = nn.Sequential(
            nn.Linear(state_dim, embed_dim), nn.Sigmoid())

        # [P43-v2] 全局意图协议条件注入通道（独立于 state_condition）
        # Embedding 层：独立 FiLM（proj 提供内容、gate 提供调制强度）
        # 每层后：AdaLN-lite（可学习 scale，初始 0 不影响预训练）
        if protocol_dim is not None:
            self.protocol_proj = nn.Linear(protocol_dim, embed_dim)
            self.protocol_gate = nn.Sequential(
                nn.Linear(protocol_dim, embed_dim), nn.Sigmoid())
            # per-layer 可学习 scale（初始 0 → 训练逐步学习协议贡献）
            self.layer_proto_scales = nn.Parameter(
                torch.zeros(self.num_layers))

        # decoder-only 层栈（因果 mask，可叠层）
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_heads,
                dim_feedforward=hidden_dim, dropout=0.0,
                batch_first=True, activation="gelu")
            for _ in range(self.num_layers)
        ])

        # 输出侧
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        if pretrained_path and pretrained_path and \
                __import__("os").path.exists(pretrained_path):
            try:
                from safetensors.torch import load_file
                sd = load_file(pretrained_path)
                if "embedding.weight" in sd:
                    w = sd["embedding.weight"]
                    if tuple(w.shape) == tuple(self.embedding.weight.shape):
                        self.embedding.weight.data.copy_(w)
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("Transformer 解码器预训练加载降级（随机）: %s", e)

        logger.info("Transformer 解码器构造: vocab=%d embed=%d layers=%d heads=%d",
                    self.vocab_size, embed_dim, self.num_layers, num_heads)

    # ── 因果 mask（decoder-only）──

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.full((seq_len, seq_len), float("-inf"),
                                     device=device), diagonal=1)

    # ── 前向 ──

    def forward(
        self,
        input_ids: torch.Tensor,
        state_condition: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        intent_protocol: Optional[torch.Tensor] = None,  # [P43-v2] 全局意图协议
        protocol_temperature: Optional[float] = None,    # [P43-v3] 叠加态坍缩温度
    ) -> Tuple[torch.Tensor, Tuple[None, None]]:
        """与 LSTM 版签名兼容：(B,S) + (B,state_dim) → logits (B,S,V) + (None,None)

        [P43-v2] 当 intent_protocol 不为 None 且 decoder 已初始化 protocol 通道时，
        协议在 embedding 层独立 FiLM + 每层后 AdaLN-lite 调制。
        [P43-v3] 叠加态坍缩：protocol_temperature 控制协议注入强度——温度越高
        （探索/发散）协议注入越弱（意图保持叠加未定形），温度越低（确定/收敛）
        协议注入越强（意图坍缩为确定方向）。坍缩系数 = sigmoid(1/T)。
        """
        B, S = input_ids.shape
        emb = self.embedding(input_ids)                       # (B,S,E)
        cond = self.state_projection(state_condition).unsqueeze(1)   # (B,1,E)
        gate = self.state_gate(state_condition).unsqueeze(1)         # (B,1,E)
        emb = emb + cond * gate

        # [P43-v2] 协议在 embedding 层独立 FiLM
        proto_emb = None
        if intent_protocol is not None and hasattr(self, "protocol_proj"):
            # [P48-V] 支持序列协议 (B,S,d)：逐位置注入；全局协议 (B,d) 保持广播
            seq_proto = intent_protocol.dim() == 3
            proto_cond = self.protocol_proj(intent_protocol)
            proto_gate = self.protocol_gate(intent_protocol)
            if not seq_proto:
                proto_cond = proto_cond.unsqueeze(1)  # (B,1,E)
                proto_gate = proto_gate.unsqueeze(1)  # (B,1,E)
            # [P43-v3] 叠加态坍缩系数：温度高→弱注入（未坍缩），温度低→强注入（坍缩）
            if protocol_temperature is not None:
                collapse = torch.sigmoid(
                    torch.tensor(1.0 / max(protocol_temperature, 1e-3),
                                 device=emb.device, dtype=emb.dtype))
                proto_gate = proto_gate * collapse
            proto_emb = proto_cond * proto_gate  # (B,S,E) 或 (B,1,E) 广播
            emb = emb + proto_emb

        pos = torch.arange(S, device=input_ids.device).unsqueeze(0)  # (1,S)
        emb = emb + self.pos_emb(pos)
        mask = self._causal_mask(S, input_ids.device)
        x = emb
        for i, layer in enumerate(self.layers):
            x = layer(x, src_mask=mask)
            # [P43-v2] 每层后协议 AdaLN-lite 调制（scale 初始 0，训练逐步学习）
            if proto_emb is not None:
                x = x + self.layer_proto_scales[i] * proto_emb
        logits = self.lm_head(x)                              # (B,S,V)
        return logits, (None, None)

    # ── 自回归生成（每步全量前向，无 KV cache）──

    def generate(
        self,
        state_condition: torch.Tensor,
        max_len: int = 64,
        temperature: float = 0.8,
        top_k: int = 30,
        start_token_id: int = 5,
        end_token_id: int = 6,
        repetition_penalty: float = 1.0,
        intent_protocol: Optional[torch.Tensor] = None,  # [P43-v2]
        protocol_temperature: Optional[float] = None,    # [P43-v3] 叠加态坍缩温度
        min_len: int = 0,                                # [P93] 最小生成长度（防低温度早停）
        prefix_ids: Optional[List[int]] = None,          # [P95] GPT 前缀（prompt tokens）
    ) -> Tuple[List[int], torch.Tensor]:
        self.eval()
        device = state_condition.device
        # [P95] GPT 前缀：prompt tokens 作为解码器可见前缀（对齐 LLM decoder-only 范式——
        # 训练 input=target[:-1] 即"前缀续写"，生成给 prompt 前缀即可泛化；此前只有
        # 常数向量调制，prompt token 信息全丢，生成与输入无关的根因）。
        # 过滤 PAD/SOS/EOS 标记（只留真实 token），前缀占位不计入 max_len（留生成空间）。
        prefix: List[int] = []
        if prefix_ids:
            prefix = [int(i) for i in prefix_ids if int(i) not in (0, 5, 6)]
            prefix = prefix[:max(1, max_len - 1)]
        generated: List[int] = [int(start_token_id)] + prefix
        gen_start = len(generated)  # 此后的新增均视为生成 token
        last_logits: Optional[torch.Tensor] = None
        for _ in range(max_len):
            inp = torch.tensor([generated], device=device)
            logits, _ = self.forward(inp, state_condition,
                                     intent_protocol=intent_protocol,
                                     protocol_temperature=protocol_temperature)
            last_logits = logits[:, -1, :]
            logits_step = last_logits / temperature
            # [P92 2026-08-11] 推理屏蔽 PAD/SOS：训练 CE ignore_index=0 忽略 PAD，
            # 但生成时 PAD(0) logits 最高（诊断实证 P91 标点/单字输出根因）→ 采样
            # 大量 PAD → 解码过滤(0,5,6)后只剩零星标点/单字。生成池只允许真实词+EOS。
            # 屏蔽只作用于输出采样池（前缀仍在输入侧可见，不受影响）。
            for _ban in (0, 5):
                if 0 <= _ban < logits_step.size(-1):
                    logits_step[0, _ban] = float("-inf")
            # [补丁41] repetition penalty：仅惩罚新生成部分（前缀是 prompt 输入，不应复读惩罚）
            if repetition_penalty > 1.0 and len(generated) > gen_start:
                for gid in set(generated[gen_start:]):
                    gid = int(gid)
                    if 0 <= gid < logits_step.size(-1):
                        if logits_step[0, gid] > 0:
                            logits_step[0, gid] /= repetition_penalty
                        else:
                            logits_step[0, gid] *= repetition_penalty
            if top_k > 0:
                top_k_val = min(top_k, logits_step.size(-1))
                values, indices = torch.topk(logits_step, top_k_val, dim=-1)
                min_val = values[:, -1].unsqueeze(-1)
                logits_step = torch.where(
                    logits_step < min_val,
                    torch.full_like(logits_step, float("-inf")),
                    logits_step)
            # [P93] 最小生成长度：未达 min_len 时屏蔽 EOS（防低温度早停）；只算生成部分
            if min_len > 0 and (len(generated) - gen_start) < min_len:
                if 0 <= end_token_id < logits_step.size(-1):
                    logits_step[0, end_token_id] = float("-inf")
            probs = F.softmax(logits_step, dim=-1)
            next_id = int(torch.multinomial(probs.squeeze(0), 1).item())
            generated.append(next_id)
            if next_id == end_token_id:
                break
        return generated, last_logits


__all__ = ["ConceptStreamDecoderTransformer"]
