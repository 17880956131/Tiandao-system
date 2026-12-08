# -*- coding: utf-8 -*-
"""频率-概率增强概念流解码器（结合版）

架构决策（2026-08-29 用户提出）：
  概念流解码器(LSTM) + 频率-概率增强四头Transformer = 结合，不是替换

  保留：
    - 概念状态投影 (state_projection)
    - 概念状态门控 (state_gate)
    - OpenVINO NPU/GPU推理接口
    - 自回归生成接口
    - 预训练权重加载

  替换：
    - LSTM → 频率-概率增强四头Transformer
    - 原因：LSTM序列建模能力弱，四头注意力长距离依赖更强

  新增：
    - 概率编码层（softmax→概率→频率）
    - 频率编码层（神经波段位置编码）
    - I头概率-频率调制
    - 输出层：logits→probability→frequency→spikes
    - ASR-TTS闭环接口
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L4_1_models.integrations.freq_prob_enhanced_fourhead import (
    FreqProbEnhancedFourHead,
    FrequencyEncoding,
    ProbabilityEncoding,
)

logger = logging.getLogger("FreqProbConceptStreamDecoder")


class FreqProbConceptStreamDecoder(nn.Module):
    """频率-概率增强概念流解码器（结合版）

    架构：
      认知矩阵状态 → state_projection → 状态条件
                                          ↓
      token_embedding + frequency_encoding + state_condition
                                          ↓
                    频率-概率增强四头Transformer (Q+K+V+I)
                                          ↓
                    state_gate 调制 → lm_head → logits
                                          ↓
                    probability → frequency → spikes → TTS
    """

    def __init__(
        self,
        vocab_size: Optional[int] = None,
        loop_depth: int = 1,
        state_context: bool = False,
        adaptive_loop: bool = False,
        max_rep_run: int = 4,
        embed_dim: int = 128,
        d_model: int = 512,
        d_k: int = 64,
        num_heads: int = 8,
        state_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
        pretrained_path: Optional[str] = None,
        embedding_adapter: Optional[Any] = None,
    ):
        super().__init__()
        if vocab_size is None:
            from common.L1_0_definitions.config.vocab_config import get_vocab_capacity
            vocab_size = get_vocab_capacity()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.d_model = d_model
        self.state_dim = state_dim
        self.num_heads = num_heads
        # [P289] 循环深度（RLT）：同层权重循环应用次数，默认 1=传统单层
        self.loop_depth = int(loop_depth)
        # [P289-②] 循环深度上限接入 architecture_limits（配置驱动，L8失败回退）
        try:
            from common.L1_0_definitions.config.architecture_limits import (
                get_limits)
            _max_ld = int(get_limits().get("max_loop_depth", 4))
            if self.loop_depth > _max_ld:
                self.loop_depth = _max_ld
        except Exception as e:  # noqa: BLE001 — L8 降级：配置不可用时不clamp
            logger.debug("__init__ 执行失败: %s", e)
        # [P289-2] 状态化上下文：前缀均值状态（信息瓶颈）
        # 位置 t 的历史 = 前 t 个 token 均值（排除自身）→ 防重复崩溃
        # [P289-3] 自适应循环步数：重复游程超阈值自动降 K
        self.adaptive_loop = bool(adaptive_loop)
        self.max_rep_run = int(max_rep_run)
        self.state_context = bool(state_context)
        # [P289-①] 循环块 dropout（训练正则，eval 自动关闭）
        self.drop = nn.Dropout(dropout)
        if self.state_context:
            self.ctx_proj = nn.Linear(d_model, d_model)
            # 可学习门控（初始 0.1，状态注入弱起点）
            self.ctx_gate = nn.Parameter(torch.full((1,), 0.1))

        # Embedding（保留概念流的外部adapter支持）
        self._external_embedding = None
        if embedding_adapter is not None:
            self._external_embedding = embedding_adapter
            self.embed_dim = embedding_adapter.embed_dim
            self.embedding = nn.Identity()
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim)

        # embed_dim → d_model 投影（四头需要d_model输入）
        self.embed_proj = nn.Linear(embed_dim, d_model)

        # 频率-概率增强四头Transformer（替代LSTM）
        self.fourhead = FreqProbEnhancedFourHead(
            d_model=d_model, d_k=d_k, num_heads=num_heads,
            vocab_size=vocab_size, dropout=dropout,
        )

        # 概念状态投影（保留概念流）
        self.state_projection = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 概念状态门控（保留概念流）
        self.state_gate = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.Sigmoid(),
        )

        # d_model → vocab 输出投影（四头内部已有，但保留独立lm_head用于预训练加载）
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # 加载预训练权重（embedding + lm_head）
        if pretrained_path and os.path.exists(pretrained_path):
            self._load_pretrained(pretrained_path)
            logger.info("从 %s 加载预训练权重", pretrained_path)
        else:
            logger.info("随机初始化频率-概率概念流解码器 (vocab=%d, d_model=%d, heads=%d)",
                        vocab_size, d_model, num_heads)

    @staticmethod
    def _prefix_copy(target: "torch.Tensor", src: "torch.Tensor", grow_dim: int) -> bool:
        """形状路由：src 仅在 grow_dim 维更小时前缀拷贝进 target，尾部保留 target 初始化。

        复用 language_checkpoint._shape_route 口径（词表新词追加在末位、前 n 行严格
        一一对应）；其余维度必须完全相等，否则拒绝（不做隐式截断）。返回是否写回成功。
        """
        try:
            if not hasattr(src, "shape") or target.dim() != src.dim():
                return False
            diffs = [i for i, (a, b) in enumerate(zip(target.shape, src.shape)) if a != b]
            if diffs != [grow_dim] or src.shape[grow_dim] >= target.shape[grow_dim]:
                return False
            idx = [slice(None)] * target.dim()
            idx[grow_dim] = slice(0, src.shape[grow_dim])
            with torch.no_grad():
                target[tuple(idx)].copy_(src.to(target.dtype))
            return True
        except Exception as e:  # noqa: BLE001 — L8：路由失败交回调用方走告警/随机初始化
            logger.debug("_prefix_copy 执行失败: %s", e)
            return False

    def _load_pretrained(self, path: str) -> None:
        """从unified_model加载预训练权重（仅embedding和lm_head）

        支持两种格式：
        - safetensors格式（.safetensors）
        - torch格式（.pt，用torch.save保存的dict）
        """
        state_dict = None
        # 先尝试safetensors
        try:
            from safetensors.torch import load_file
            state_dict = load_file(path)
            logger.info("  safetensors格式加载成功")
        except Exception as e:
            logger.error("_load_pretrained 执行失败: %s", e)
            # 失败则尝试torch.load
            try:
                import torch
                state_dict = torch.load(path, map_location="cpu", weights_only=False)
                logger.info("  torch格式加载成功")
            except Exception as e2:
                logger.warning("加载预训练权重失败（safetensors和torch都失败）: %s", e2)
                return

        if not isinstance(state_dict, dict):
            logger.warning("预训练权重格式不是dict，跳过")
            return

        if 'embedding.weight' in state_dict:
            emb = state_dict['embedding.weight']
            if hasattr(emb, 'shape') and emb.shape == (self.vocab_size, self.embed_dim):
                self.embedding.weight.data.copy_(emb)
                logger.info("  加载 embedding.weight: %s", tuple(emb.shape))
            elif self._prefix_copy(self.embedding.weight.data, emb, 0):
                logger.info(
                    "  形状路由 embedding.weight 前缀拷贝: %s → %s（尾部 %d 行保留初始化）",
                    tuple(emb.shape), (self.vocab_size, self.embed_dim),
                    self.vocab_size - int(emb.shape[0]))
            else:
                logger.warning("  embedding.weight形状不匹配: 期望%s, 实际%s",
                               (self.vocab_size, self.embed_dim),
                               tuple(emb.shape) if hasattr(emb, 'shape') else 'N/A')

        if 'lm_head.weight' in state_dict:
            lmh = state_dict['lm_head.weight']
            if hasattr(lmh, 'shape'):
                # lm_head权重形状可能是(vocab, d_model)或(vocab, embed_dim)
                # 需要适配到self.lm_head.weight (vocab, d_model)
                if lmh.shape[0] == self.vocab_size:
                    if lmh.shape[1] == self.d_model:
                        self.lm_head.weight.data.copy_(lmh)
                        logger.info("  加载 lm_head.weight: %s", tuple(lmh.shape))
                    elif lmh.shape[1] <= self.d_model:
                        # 用前N维初始化，其余随机
                        self.lm_head.weight.data[:, :lmh.shape[1]] = lmh
                        logger.info("  加载 lm_head.weight(截断适配): %s → %s",
                                    tuple(lmh.shape), tuple(self.lm_head.weight.shape))
                    else:
                        logger.warning("  lm_head.weight维度超过d_model，跳过")
                elif lmh.shape[0] < self.vocab_size and lmh.shape[1] == self.d_model \
                        and self._prefix_copy(self.lm_head.weight.data, lmh, 0):
                    logger.info(
                        "  形状路由 lm_head.weight 前缀拷贝: %s → %s（尾部 %d 行保留初始化）",
                        tuple(lmh.shape), (self.vocab_size, self.d_model),
                        self.vocab_size - int(lmh.shape[0]))
                else:
                    logger.warning("  lm_head.weight vocab不匹配: 期望%d, 实际%d",
                                   self.vocab_size, lmh.shape[0])

    def forward(
        self,
        input_ids: torch.Tensor,
        state_condition: torch.Tensor,
        freq_features: Optional[torch.Tensor] = None,
        ctx_state: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """前向传播

        Args:
            input_ids: (B, seq_len) 输入token
            state_condition: (B, state_dim) 认知矩阵状态
            freq_features: (B, seq_len, 128) 频率特征（可选）

        Returns:
            {
                "logits": (B, seq_len, vocab_size),
                "probabilities": 概率分布,
                "firing_rates": 发放频率,
                "frequency_encoding": 频率编码,
                "state_gate": 状态门控,
                "attention_info": 注意力信息,
            }
        """
        # 设备同步：确保所有张量在同一个设备上
        target_device = input_ids.device
        if self.embedding.weight.device != target_device:
            self.to(target_device)
        if state_condition.device != target_device:
            state_condition = state_condition.to(target_device)
        if freq_features is not None and freq_features.device != target_device:
            freq_features = freq_features.to(target_device)

        # Embedding
        if self._external_embedding is not None:
            emb = self._external_embedding(input_ids)
        else:
            emb = self.embedding(input_ids)  # (B, L, embed_dim)

        # embed_dim → d_model
        x = self.embed_proj(emb)  # (B, L, d_model)

        # 概念状态投影 + 门控（保留概念流）
        state_proj = self.state_projection(state_condition)  # (B, d_model)
        state_g = self.state_gate(state_condition)  # (B, d_model)

        # 状态条件注入：加到输入上（类似LSTM的h0初始化）
        x = x + state_proj.unsqueeze(1) * 0.1

        # [P289-2] 状态化上下文：前缀均值状态注入（信息瓶颈）
        # 训练：cumsum 并行（位置 t 状态 = 前 t 个 token 均值，排除自身）；
        # 生成：外部传入 ctx_state（O(1) 递推，不重算历史）
        if self.state_context:
            if ctx_state is not None:
                ctx = ctx_state.unsqueeze(1)  # (B, 1, d) 外部递推状态
            else:
                hist_sum = torch.cumsum(x, dim=1) - x  # 不含当前位置
                n = torch.arange(
                    1, x.size(1) + 1, device=x.device,
                    dtype=torch.float32).view(1, -1, 1)
                ctx = hist_sum / n  # (B, L, d) 每位置历史均值
            x = x + self.ctx_proj(ctx) * torch.sigmoid(self.ctx_gate)

        # 频率-概率增强四头Transformer（替代LSTM）
        # [P289] 循环深度：同一四头块权重循环 loop_depth 次（RLT 思路）
        # → 有效深度 ×K，权重/参数量不变（仅激活显存随 K 增长）
        loop_depth = int(kwargs.pop(
            "loop_depth", getattr(self, "loop_depth", 1)))
        attn_output = x
        fourhead_out = {}
        for _ in range(max(1, loop_depth)):
            fourhead_out = self.fourhead(
                attn_output, freq_features=freq_features,
                consciousness_state=state_proj,  # I头接收概念状态
                **kwargs,
            )
            attn_output = fourhead_out.get("hidden_state", attn_output)
            if attn_output is None:
                attn_output = x
            # 状态门控调制（保留概念流的核心机制）
            attn_output = attn_output * (1.0 + state_g.unsqueeze(1))
            # [P289-①] 循环块 dropout（训练正则，防过拟合重复）
            attn_output = self.drop(attn_output)

        # 独立lm_head输出（保留预训练权重路径）
        logits_lm = self.lm_head(attn_output)  # (B, L, vocab)

        # 融合四头输出和lm_head输出
        # [2026-10-08 修复] 实测装配链中四头 vocab（2048 codebook 容量）与 lm_head
        # vocab（2084 tokenizer 容量）可能不一致（不同配置来源），直接相加抛
        # RuntimeError → e2e loss 降级 None → 训练无梯度。防御：对齐最小维度再融合。
        _fh = fourhead_out["output"]
        if _fh.shape[-1] != logits_lm.shape[-1]:
            logger.debug("[freq_prob] 融合维度对齐: fourhead=%d lm_head=%d",
                         _fh.shape[-1], logits_lm.shape[-1])
            _m = min(_fh.shape[-1], logits_lm.shape[-1])
            _fh = _fh[..., :_m]
            logits_lm = logits_lm[..., :_m]
        logits = _fh * 0.5 + logits_lm * 0.5

        # 缓存最后一步的隐藏态（用于compat接口）
        self._last_hidden = (attn_output[:, -1, :].unsqueeze(0),  # h: (1, B, d_model)
                             torch.zeros_like(attn_output[:, -1, :]).unsqueeze(0))  # c

        return {
            "logits": logits,
            "probabilities": fourhead_out["probabilities"],
            "firing_rates": fourhead_out["firing_rates"],
            "frequency_encoding": fourhead_out["frequency_encoding"],
            "state_gate": state_g,
            "state_projection": state_proj,
            "attention_info": fourhead_out["attention_info"],
            "head_freq_masks": fourhead_out["head_freq_masks"],
            "attn_output": attn_output,
        }

    def forward_compat(
        self,
        input_ids: torch.Tensor,
        state_condition: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """兼容原LSTM版接口：返回 (logits, hidden) 元组

        用于core.py的compute_end_to_end_loss等旧代码路径。
        hidden用最后一步的attn_output模拟LSTM的(h, c)状态。
        """
        out = self.forward(input_ids, state_condition)
        logits = out["logits"]
        # 模拟LSTM hidden: (h, c)，形状 (num_layers=1, B, hidden_size)
        h = out["attn_output"][:, -1, :].unsqueeze(0)  # (1, B, d_model)
        c = torch.zeros_like(h)
        return logits, (h, c)

    def generate(
        self,
        state_condition: torch.Tensor,
        max_len: int = 32,
        temperature: float = 0.8,
        top_k: int = 30,
        start_token_id: int = 5,
        end_token_id: int = 6,
        repetition_penalty: float = 1.0,
        min_len: int = 0,
        prefix_ids: Optional[List[int]] = None,
        intent_protocol: Optional[torch.Tensor] = None,
        protocol_temperature: float = 1.0,
        adaptive_loop: Optional[bool] = None,
        max_rep_run: Optional[int] = None,
    ) -> Tuple[List[int], torch.Tensor]:
        """自回归生成（与ConceptStreamDecoder接口对齐）

        [2026-08-29] 添加intent_protocol/protocol_temperature参数兼容E2ELanguageBridge调用。
        当前FreqProb解码器暂不支持协议注入，参数接收但忽略（L8降级）。
        """
        self.eval()
        device = state_condition.device

        prefix: List[int] = []
        if prefix_ids:
            prefix = [int(i) for i in prefix_ids if int(i) not in (0, 5, 6)]
            prefix = prefix[:max(1, max_len - 1)]

        generated = [start_token_id] + prefix
        last_logits = None

        # [P289-3] 自适应循环步数：重复游程超阈值 → 自动降 K
        adaptive = (self.adaptive_loop if adaptive_loop is None
                    else bool(adaptive_loop))
        rep_limit = (self.max_rep_run if max_rep_run is None
                     else int(max_rep_run))
        eff_depth = self.loop_depth

        # [P289-2] 状态化上下文递推：只喂新 token + 前缀均值状态
        ctx_state = None      # 历史前缀均值（O(1) 状态）
        ctx_count = 0
        for step in range(max_len + len(prefix)):
            if adaptive and step > 1:
                # 最近连续重复游程检测
                run = 1
                for i in range(len(generated) - 1, 0, -1):
                    if generated[i] == generated[i - 1]:
                        run += 1
                    else:
                        break
                if run > rep_limit and eff_depth > 1:
                    eff_depth = 1  # 检测到重复 → 降循环深度
            if self.state_context and step > 0:
                current_ids = torch.tensor(
                    [generated[-1:]], device=device)
            else:
                current_ids = torch.tensor([generated], device=device)
            out = self.forward(
                current_ids, state_condition,
                ctx_state=ctx_state, loop_depth=eff_depth)
            if self.state_context:
                # 更新前缀均值：mean = (mean*n + h_new) / (n+1)
                with torch.no_grad():
                    last_h = out["attn_output"][:, -1, :]  # (1, d)
                    if ctx_state is None:
                        ctx_state = last_h.clone()
                        ctx_count = 1
                    else:
                        ctx_state = (ctx_state * ctx_count +
                                     last_h) / (ctx_count + 1)
                        ctx_count += 1
            logits_step = out["logits"][0, -1, :] / temperature

            # 屏蔽PAD/SOS
            for _ban in (0, 5):
                if 0 <= _ban < logits_step.size(-1):
                    logits_step[_ban] = float('-inf')

            # 重复惩罚
            if repetition_penalty > 1.0 and len(generated) > len(prefix) + 1:
                for gid in set(generated[len(prefix)+1:]):
                    gid = int(gid)
                    if 0 <= gid < logits_step.size(-1):
                        if logits_step[gid] > 0:
                            logits_step[gid] /= repetition_penalty
                        else:
                            logits_step[gid] *= repetition_penalty

            # top-k
            if top_k > 0:
                top_k_val = min(top_k, logits_step.size(-1))
                values, indices = torch.topk(logits_step, top_k_val)
                min_val = values[-1]
                logits_step = torch.where(
                    logits_step < min_val,
                    torch.full_like(logits_step, float('-inf')),
                    logits_step
                )

            # 最小长度屏蔽EOS
            if min_len > 0 and (len(generated) - len(prefix) - 1) < min_len:
                if 0 <= end_token_id < logits_step.size(-1):
                    logits_step[end_token_id] = float('-inf')

            probs = F.softmax(logits_step, dim=-1)
            next_id = torch.multinomial(probs, 1).item()
            generated.append(next_id)
            last_logits = out["logits"][0, -1, :]

            if next_id == end_token_id:
                break

        return generated, last_logits

    def generate_spikes(self, logits: torch.Tensor) -> Dict[str, Any]:
        """输出层：logits→probability→frequency→spikes（ASR-TTS闭环接口）"""
        return self.fourhead.generate_spikes(logits)

    def get_status(self) -> Dict[str, Any]:
        return {
            "type": "freq_prob_concept_stream_decoder",
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "state_dim": self.state_dim,
            "base_attention": self.fourhead.get_status()["base_attention"],
            "concept_state_management": True,
            "frequency_encoding": True,
            "probability_encoding": True,
            "asr_tts_loop_interface": True,
            "params": sum(p.numel() for p in self.parameters()),
        }


__all__ = ["FreqProbConceptStreamDecoder"]
