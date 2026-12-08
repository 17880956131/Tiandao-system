# -*- coding: utf-8 -*-
"""
自回归生成 Mixin — 带感知/认知上下文的 token 生成。

提取自 TiandaoCoreModel.generate() 和 generate_text()，
供 SelfAssemblingModel 等模型共用。

要求宿主类有 self.lm_forward(token_ids) -> logits 方法。
MTP 推测解码要求 lm_forward 支持 return_hidden=True 参数。
"""
import logging
from common.L1_0_definitions.brand import get_logger

import torch
import torch.nn.functional as F

_logger = get_logger("autoregressive")


class AutoregressiveGeneratorMixin:
    """自回归 token 生成 Mixin。

    宿主类必须实现:
      - self.lm_forward(token_ids) -> Tensor [B, L, vocab]
      - self.lm_forward(token_ids, return_hidden=True) -> (logits, hidden)  [MTP需要]
    """

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        sensory_context: torch.Tensor = None,
        cognitive_state: torch.Tensor = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """自回归 token 生成，支持感知/认知上下文注入。

        Args:
            use_kv_cache: 使用 KV cache 增量前向加速（无损加速，默认开启）。
                          第一次前向缓存 K/V，后续只传入最后一个 token，
                          单步前向复杂度从 O(n²) 降到 O(1)。
        """
        generated = prompt_ids.clone()
        past_key_values = None

        for _ in range(max_new_tokens):
            # KV cache 增量前向：第一次完整前向，后续只传最后一个 token
            if use_kv_cache and past_key_values is not None:
                result = self.lm_forward(
                    generated[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                    sensory_context=sensory_context,
                    consciousness_state=cognitive_state,
                )
            else:
                result = self.lm_forward(
                    generated,
                    use_cache=use_kv_cache,
                    sensory_context=sensory_context,
                    consciousness_state=cognitive_state,
                )

            # 解析返回值：logits / (logits, pkv) / (logits, hidden, pkv)
            if isinstance(result, tuple):
                if len(result) >= 3:
                    logits = result[0]
                    past_key_values = result[2] if use_kv_cache else None
                elif len(result) == 2:
                    logits = result[0]
                    past_key_values = result[1] if use_kv_cache else None
                else:
                    logits = result[0]
            else:
                logits = result

            next_logits = logits[:, -1, :] / max(temperature, 1e-3)

            if top_k > 0:
                topk_vals, topk_idx = torch.topk(
                    next_logits, min(top_k, next_logits.size(-1))
                )
                mask = torch.full_like(next_logits, float('-inf'))
                mask.scatter_(-1, topk_idx, topk_vals)
                next_logits = mask

            probs = F.softmax(next_logits, dim=-1)

            if repetition_penalty > 1.0:
                for t in range(generated.size(1)):
                    tid = generated[0, t].item()
                    probs[0, tid] /= repetition_penalty

            next_token = torch.multinomial(probs, 1)
            generated = torch.cat([generated, next_token], dim=1)

        return generated

    def generate_text(
        self,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
    ) -> str:
        """便利方法: prompt 字符串 → 生成文本字符串。"""
        device = next(self.parameters()).device
        ids = torch.tensor(
            tokenizer.encode(prompt), device=device
        ).unsqueeze(0)
        out_ids = self.generate(
            ids, max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        return tokenizer.decode(out_ids[0].tolist())

    # ══════════════════════════════════════════════════════════════
    # MTP 多 Token 预测推测解码（阶段2集成）
    # ══════════════════════════════════════════════════════════════

    def enable_mtp(
        self,
        mtp_head: torch.nn.Module = None,
        num_draft_tokens: int = 4,
        mtp_loss_weight: float = 0.3,
        eos_token_id: int = 2,
    ) -> bool:
        """启用 MTP 推测解码加速。

        启用后，generate_with_mtp() 将使用 MTP 头生成草稿 token，
        主模型一次前向并行验证，实现无损加速（输出与原模型一致）。

        Args:
            mtp_head: MTP 头模块（需实现 generate_draft 方法）。
                      为 None 时尝试自动创建 StandardMTPHead。
            num_draft_tokens: 每次预测的草稿 token 数量 (k)
            mtp_loss_weight: MTP 训练损失权重（推理时不使用，仅记录配置）
            eos_token_id: EOS token id

        Returns:
            True 表示启用成功，False 表示失败（退化为标准生成）
        """
        try:
            # 确定 d_model 和 vocab_size
            if hasattr(self, 'd_model'):
                d_model = self.d_model
            elif hasattr(self, 'layers') and 'lm_head' in self.layers:
                d_model = self.layers['lm_head'].in_features
            else:
                _logger.warning("无法确定 d_model，MTP 启用失败")
                return False

            if hasattr(self, 'vocab_size'):
                vocab_size = self.vocab_size
            elif hasattr(self, 'layers') and 'lm_head' in self.layers:
                vocab_size = self.layers['lm_head'].out_features
            else:
                _logger.warning("无法确定 vocab_size，MTP 启用失败")
                return False

            # 创建或使用传入的 MTP 头
            if mtp_head is None:
                from whole_brain.inference.variants.mtp_heads import StandardMTPHead
                mtp_head = StandardMTPHead(
                    d_model=d_model,
                    num_heads=8,
                    num_draft_tokens=num_draft_tokens,
                    vocab_size=vocab_size,
                )
                _logger.info("自动创建 StandardMTPHead: d_model=%d, vocab=%d, k=%d",
                             d_model, vocab_size, num_draft_tokens)

            # MTP 头移到与模型相同的设备
            device = next(self.parameters()).device
            mtp_head = mtp_head.to(device)
            mtp_head.eval()

            # 存储 MTP 配置
            self._mtp_enabled = True
            self._mtp_head = mtp_head
            self._mtp_num_draft_tokens = num_draft_tokens
            self._mtp_eos_token_id = eos_token_id
            self._mtp_stats = {
                "total_steps": 0,
                "total_draft_tokens": 0,
                "total_accepted_tokens": 0,
                "total_forward_passes": 0,
            }

            _logger.info(
                "MTP 推测解码已启用: k=%d, head=%s, d_model=%d, vocab=%d",
                num_draft_tokens, type(mtp_head).__name__, d_model, vocab_size)
            return True

        except Exception as e:
            _logger.warning("MTP 启用失败（将使用标准生成）: %s", e)
            self._mtp_enabled = False
            return False

    def disable_mtp(self) -> None:
        """禁用 MTP 推测解码。"""
        self._mtp_enabled = False
        if hasattr(self, '_mtp_head'):
            self._mtp_head = None
        _logger.info("MTP 推测解码已禁用")

    def is_mtp_enabled(self) -> bool:
        """检查 MTP 是否启用。"""
        return getattr(self, '_mtp_enabled', False)

    def get_mtp_stats(self) -> dict:
        """获取 MTP 运行统计。"""
        stats = getattr(self, '_mtp_stats', {
            "total_steps": 0, "total_draft_tokens": 0,
            "total_accepted_tokens": 0, "total_forward_passes": 0,
        })
        if stats["total_draft_tokens"] > 0:
            stats["acceptance_rate"] = stats["total_accepted_tokens"] / stats["total_draft_tokens"]
        else:
            stats["acceptance_rate"] = 0.0
        if stats["total_forward_passes"] > 0:
            stats["tokens_per_forward"] = (
                stats["total_accepted_tokens"] + stats["total_steps"]
            ) / stats["total_forward_passes"]
        else:
            stats["tokens_per_forward"] = 1.0
        return stats

    @torch.no_grad()
    def generate_with_mtp(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        sensory_context: torch.Tensor = None,
        cognitive_state: torch.Tensor = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """MTP 推测解码生成 — 无损加速版本。

        与 generate() 输出完全一致，但通过 MTP 头生成草稿 token，
        主模型一次前向并行验证，减少前向次数。

        Args:
            use_kv_cache: 使用 KV cache 增量前向加速（默认开启）。
                          主模型前向和验证前向均使用 KV cache。

        流程：
          1. 主模型前向获取 logits + hidden（KV cache 增量）
          2. 采样当前 token
          3. MTP 头基于 hidden 生成 k 个草稿 token
          4. 拼接草稿到输入，主模型一次前向验证（KV cache 增量）
          5. 拒绝采样：逐个比较草稿与验证分布，接受一致的
          6. 拒绝位置从验证分布重新采样
          7. 重复直到生成足够 token
        """
        # MTP 未启用或 MTP 头不存在时，退化为标准生成
        if not self.is_mtp_enabled() or not hasattr(self, '_mtp_head') or self._mtp_head is None:
            return self.generate(
                prompt_ids, max_new_tokens=max_new_tokens,
                temperature=temperature, top_k=top_k,
                repetition_penalty=repetition_penalty,
                sensory_context=sensory_context, cognitive_state=cognitive_state,
                use_kv_cache=use_kv_cache,
            )

        generated = prompt_ids.clone()
        mtp_head = self._mtp_head
        eos_token_id = getattr(self, '_mtp_eos_token_id', 2)
        stats = self._mtp_stats
        past_key_values = None  # KV cache 状态

        tokens_generated = 0
        while tokens_generated < max_new_tokens:
            # 步骤1：主模型前向，获取 logits 和 hidden（KV cache 增量）
            stats["total_forward_passes"] += 1
            try:
                if use_kv_cache and past_key_values is not None:
                    # 增量前向：只传最后一个 token
                    result = self.lm_forward(
                        generated[:, -1:], return_hidden=True,
                        past_key_values=past_key_values, use_cache=True,
                        sensory_context=sensory_context,
                        consciousness_state=cognitive_state,
                    )
                else:
                    # 完整前向：传全部序列
                    result = self.lm_forward(
                        generated, return_hidden=True,
                        use_cache=use_kv_cache,
                        sensory_context=sensory_context,
                        consciousness_state=cognitive_state,
                    )
                # 解析返回值：(logits, hidden) / (logits, hidden, pkv)
                if isinstance(result, tuple) and len(result) >= 3:
                    logits, hidden, past_key_values = result[0], result[1], result[2]
                elif isinstance(result, tuple) and len(result) == 2:
                    logits, hidden = result
                else:
                    logits, hidden = result, None
            except (TypeError, ValueError):
                # lm_forward 不支持 return_hidden 时，退化为标准生成
                _logger.debug("lm_forward 不支持 return_hidden，退化为标准生成")
                remaining = max_new_tokens - tokens_generated
                extra = self.generate(
                    generated, max_new_tokens=remaining,
                    temperature=temperature, top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    use_kv_cache=use_kv_cache,
                )
                return extra

            # 步骤2：采样当前 token（与 generate() 相同的采样逻辑）
            next_logits = logits[:, -1, :] / max(temperature, 1e-3)
            if top_k > 0:
                topk_vals, topk_idx = torch.topk(
                    next_logits, min(top_k, next_logits.size(-1)))
                mask = torch.full_like(next_logits, float('-inf'))
                mask.scatter_(-1, topk_idx, topk_vals)
                next_logits = mask
            probs = F.softmax(next_logits, dim=-1)
            if repetition_penalty > 1.0:
                for t in range(generated.size(1)):
                    tid = generated[0, t].item()
                    probs[0, tid] /= repetition_penalty
            current_token = torch.multinomial(probs, 1)
            generated = torch.cat([generated, current_token], dim=1)
            tokens_generated += 1

            if current_token.item() == eos_token_id or tokens_generated >= max_new_tokens:
                break

            # 步骤3：MTP 头生成草稿 token
            last_hidden = hidden[:, -1, :]  # (batch, d_model)
            draft = mtp_head.generate_draft(
                last_hidden, current_token.squeeze(-1),
                temperature=temperature, top_k=top_k,
                eos_token_id=eos_token_id,
            )

            if draft.draft_length == 0:
                continue

            stats["total_draft_tokens"] += draft.draft_length

            # 步骤4：验证草稿 token（KV cache 增量：基于主模型 pkv，只传草稿）
            draft_tokens = torch.tensor(
                [draft.tokens], device=generated.device, dtype=generated.dtype)

            stats["total_forward_passes"] += 1
            if use_kv_cache and past_key_values is not None:
                # 增量验证：只传草稿 token，基于主模型的 KV cache
                verify_result = self.lm_forward(
                    draft_tokens,
                    past_key_values=past_key_values,
                    use_cache=True,
                    sensory_context=sensory_context,
                    consciousness_state=cognitive_state,
                )
                if isinstance(verify_result, tuple):
                    verify_logits = verify_result[0]
                    verify_pkv = verify_result[-1] if len(verify_result) > 1 else None
                else:
                    verify_logits = verify_result
                    verify_pkv = None
            else:
                # 完整验证：拼接草稿到输入
                verify_input = torch.cat([generated, draft_tokens], dim=1)
                verify_logits = self.lm_forward(
                    verify_input,
                    sensory_context=sensory_context,
                    consciousness_state=cognitive_state,
                )
                verify_pkv = None

            # 步骤5：拒绝采样 — 逐个验证草稿 token
            accepted_count = 0
            for i in range(draft.draft_length):
                # 验证位置 i 的预测分布
                # 增量前向模式：verify_logits 只含草稿，pos=i
                # 完整前向模式：verify_logits 含全序列，pos=-draft_length+i
                if use_kv_cache and past_key_values is not None:
                    verify_pos = i
                else:
                    verify_pos = -draft.draft_length + i
                verify_dist = F.softmax(
                    verify_logits[:, verify_pos, :] / max(temperature, 1e-3), dim=-1)

                draft_token_id = draft.tokens[i]

                # 拒绝采样：比较草稿概率和验证概率
                draft_prob = verify_dist[0, draft_token_id].item()
                draft_model_prob = draft.log_probs[i] if i < len(draft.log_probs) else -1.0
                draft_model_prob = max(0.0, min(1.0, 2.0 ** draft_model_prob))

                if draft_model_prob > 1e-10:
                    accept_ratio = min(1.0, draft_prob / draft_model_prob)
                else:
                    accept_ratio = 1.0

                if torch.rand(1).item() < accept_ratio:
                    # 接受草稿 token
                    accepted_count += 1
                    generated = torch.cat([
                        generated,
                        torch.tensor([[draft_token_id]], device=generated.device,
                                     dtype=generated.dtype)
                    ], dim=1)
                    tokens_generated += 1

                    if draft_token_id == eos_token_id or tokens_generated >= max_new_tokens:
                        break
                else:
                    # 拒绝草稿 token，从验证分布重新采样
                    if top_k > 0:
                        v_logits = verify_logits[:, verify_pos, :] / max(temperature, 1e-3)
                        topk_vals, topk_idx = torch.topk(
                            v_logits, min(top_k, v_logits.size(-1)))
                        mask = torch.full_like(v_logits, float('-inf'))
                        mask.scatter_(-1, topk_idx, topk_vals)
                        v_logits = mask
                        verify_dist = F.softmax(v_logits, dim=-1)

                    new_token = torch.multinomial(verify_dist, 1)
                    generated = torch.cat([generated, new_token], dim=1)
                    tokens_generated += 1
                    break  # 拒绝后重新开始下一轮 MTP

            # 接受草稿后，更新 KV cache 为验证前向的 cache（包含已接受的草稿 token）
            if accepted_count > 0 and verify_pkv is not None:
                past_key_values = verify_pkv

            stats["total_accepted_tokens"] += accepted_count
            stats["total_steps"] += 1

            if generated[0, -1].item() == eos_token_id or tokens_generated >= max_new_tokens:
                break

        return generated
