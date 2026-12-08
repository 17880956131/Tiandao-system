# -*- coding: utf-8 -*-
"""GenerateMixin — 自回归生成与响应

从 SelfAssemblingModel 拆分（2026-09-18），负责：
- generate：自回归生成 token 序列
- respond：从 prompt 生成文本响应
- generate_from_cognitive_state：从认知状态生成 token 序列
- respond_from_cognitive_state：从认知状态生成自然语言文本

依赖主类持有：lm_forward() / layers / get_tokenizer()
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger("SelfAssemblingModel.Generate")


class GenerateMixin:
    """自回归生成 Mixin

    用法：主类继承本 Mixin，即可获得 generate / respond 等生成能力。
    依赖主类持有 layers / lm_forward() 等实例属性。
    """

    def generate(self, input_ids, max_new_tokens: int = 64,
                 temperature: float = 0.7, top_k: int = 40,
                 use_kv_cache: bool = True) -> torch.Tensor:
        """自回归生成 token 序列

        Args:
            use_kv_cache: 使用 KV cache 增量前向加速（无损加速，默认开启）。
        """
        self.eval()
        generated = input_ids.clone()
        past_key_values = None
        # [P418] RadixCache 跨轮前缀复用：命中则复用历史 KV，只算新段（默认关，配置开）
        _rc = getattr(self, '_radix_cache', None) if getattr(self, '_radix_cache_enabled', False) else None
        _match_len = 0
        if _rc is not None:
            try:
                _match_len, _kv = _rc.longest_prefix_match(generated[0].tolist())
                if _match_len > 0 and _kv is not None:
                    past_key_values = _kv
                    self._kv_global_len = 0  # 强制 forward 按缓存实际长度兜底
            except Exception as e:
                logger.warning("generate 执行失败: %s", e)
                _match_len = 0
        _first = True
        for _ in range(max_new_tokens):
            if use_kv_cache and past_key_values is not None:
                result = self.lm_forward(generated[:, -1:], past_key_values=past_key_values, use_cache=True)
            elif _first and _match_len > 0:
                # 前缀命中首步：只算新段（past 由缓存提供）
                result = self.lm_forward(generated[:, _match_len:],
                                         past_key_values=past_key_values, use_cache=True)
            else:
                result = self.lm_forward(generated, use_cache=use_kv_cache)
            _first = False
            if isinstance(result, tuple):
                logits = result[0]
                past_key_values = result[1] if use_kv_cache and len(result) > 1 else None
            else:
                logits = result
            # [P559] 学习式 KV 合并接入点（配置门控，默认 kv_merge_learn.enabled=false 不生效）
            if past_key_values is not None and hasattr(past_key_values, "layers") \
                    and len(past_key_values.layers) > 0:
                try:
                    from common.L2_0_tools.kv_cache import maybe_learned_merge
                    _seq = past_key_values.layers[0].keys.shape[2]
                    past_key_values, _applied = maybe_learned_merge(past_key_values, _seq)
                except Exception as e:
                    logger.warning("generate 执行失败: %s", e)
            next_logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k > 0:
                top_k_val = min(top_k, next_logits.size(-1))
                v, _ = torch.topk(next_logits, top_k_val)
                next_logits[next_logits < v[:, -1:]] = -float('inf')
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)
        # [P418] 生成结束：整段 KV 存入 RadixCache（供下一轮前缀复用）
        if _rc is not None and past_key_values is not None:
            try:
                _rc.insert_kv(generated[0].tolist(), past_key_values)
            except Exception as e:
                logger.warning("generate 执行失败: %s", e)
        return generated

    def respond(self, prompt: str, max_new_tokens: int = 64,
               temperature: float = 0.7) -> str:
        from common.L4_0_engines.language.tokenizer.tokenizer import get_tokenizer
        tokenizer = get_tokenizer()
        device = next(self.parameters()).device

        input_ids = torch.tensor(
            tokenizer.encode(prompt, max_len=min(len(prompt) + 10, 256)),
            device=device
        ).unsqueeze(0)

        generated_ids = self.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

        full_text = tokenizer.decode(generated_ids[0].tolist())
        return full_text[len(prompt):] if len(full_text) > len(prompt) else full_text

    def generate_from_cognitive_state(self, cognitive_state: torch.Tensor,
                                       max_new_tokens: int = 32,
                                       temperature: float = 0.7,
                                       top_k: int = 20,
                                       top_p: float = 0.9,
                                       repetition_penalty: float = 1.2) -> torch.Tensor:
        """从认知状态(256D)生成文本 token 序列。

        [P0-fix 2026-07-29] 关键修复: 每步生成经过 core_encoder 进行 self-attention,
        而非直接 lm_head。原实现完全绕过 core_encoder 导致每个 token 独立生成 → BPE 碎片。

        [P274 2026-09-13] 采样升级: 原实现确定性 argmax（temperature 仅缩放，无多样性），
        实证 8/8 输出 "pleased suspect…" 固定循环。改为项目标准采样（与 e2e_bridge 一致）：
        temperature 缩放 + top_k 过滤 + top_p 核采样 + repetition_penalty 防复读 + multinomial。

        生成流程:
          cognitive_state(256D) → cognitive_to_language(→d_model) → lang_seed
          第1步: lm_head(lang_seed) → first_token
          第2+步: core_encoder(hidden) → lm_head(processed[-1]) → next_token
                  embedding(next_token) → cat to hidden
        """
        self.eval()
        if cognitive_state.dim() == 1:
            cognitive_state = cognitive_state.unsqueeze(0)

        def _sample(_logits: torch.Tensor, _gen: torch.Tensor) -> torch.Tensor:
            """统一采样：缩放 → top_k 过滤 → top_p 核 → 重复惩罚 → multinomial"""
            _lg = _logits.reshape(-1, _logits.size(-1)) / max(temperature, 1e-6)
            if top_k > 0:
                _k = min(top_k, _lg.size(-1))
                _tv, _ti = torch.topk(_lg, _k)
                _mask = torch.full_like(_lg, float("-inf"))
                _mask.scatter_(-1, _ti, _tv)
                _lg = _mask
            _pr = torch.softmax(_lg, dim=-1)
            if top_p < 1.0:
                _sorted, _sid = torch.sort(_pr, descending=True, dim=-1)
                _cum = torch.cumsum(_sorted, dim=-1)
                _keep = _cum <= top_p
                _keep[..., 0] = True
                _sorted_pr = torch.where(_keep, _sorted, torch.zeros_like(_sorted))
                _pr = torch.zeros_like(_pr).scatter_(-1, _sid, _sorted_pr)
            if repetition_penalty > 1.0:
                for _t in range(_gen.size(1)):
                    _tid = int(_gen[0, _t].item())
                    _pr[0, _tid] /= repetition_penalty
            _nxt = torch.multinomial(_pr, 1)
            return _nxt

        # 1. 认知状态 → 语言种子
        lang_seed = self.layers["cognitive_to_language"](cognitive_state)  # [1, d_model]

        # 2. 生成第一个 token（直接从 lang_seed 预测）
        first_logits = self.layers["lm_head"](lang_seed)
        first_token = _sample(first_logits, torch.zeros(1, 0, dtype=torch.long))  # [1, 1]
        generated = first_token

        # 3. 构建输入序列: lang_seed 作为初始 "虚拟 embedding"
        hidden = lang_seed.unsqueeze(1)  # [1, 1, d_model]

        # 4. 自回归生成（关键修复: 每步经过 core_encoder）
        for _ in range(max_new_tokens - 1):
            # 4a. 经过 core_encoder 进行 self-attention（上下文理解）
            processed = self._run_core_encoder(hidden)  # [1, T, d_model]

            # 4b. 用最后一步的 hidden 预测下一个 token
            logits = self.layers["lm_head"](processed[:, -1:, :])  # [1, 1, vocab]
            next_token = _sample(logits, generated)
            generated = torch.cat([generated, next_token], dim=1)

            # 4c. 获取下一个 token 的 embedding 并拼接到序列
            next_emb = self.layers["embedding"](next_token)  # [1, 1, d_model]
            hidden = torch.cat([hidden, next_emb], dim=1)

        return generated

    def respond_from_cognitive_state(self, cognitive_state,
                                      max_new_tokens: int = 32,
                                      temperature: float = 0.7) -> str:
        """从认知状态生成自然语言文本。"""
        from common.L4_0_engines.language.tokenizer.tokenizer import get_tokenizer
        tokenizer = get_tokenizer()
        device = next(self.parameters()).device
        if isinstance(cognitive_state, np.ndarray):
            cognitive_state = torch.from_numpy(cognitive_state).float()
        cognitive_state = cognitive_state.to(device)
        generated_ids = self.generate_from_cognitive_state(
            cognitive_state, max_new_tokens=max_new_tokens, temperature=temperature)
        text = tokenizer.decode(generated_ids[0].tolist())
        return text
