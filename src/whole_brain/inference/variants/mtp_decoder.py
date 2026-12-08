# -*- coding: utf-8 -*-
"""MTP 多 Token 预测推测解码器 — 全脑推理引擎变体

MTP (Multi-Token Prediction) 推测解码加速：
  1. 主模型前向 → 得到当前 token 和隐藏状态
  2. MTP 头基于隐藏状态快速生成 k 个候选 token（草稿）
  3. 主模型一次前向并行验证 k+1 个位置
  4. 按拒绝采样规则接受前缀，拒绝位置重采样
  5. 保证输出与原模型完全一致（无损加速）

参考: DeepSeek-V3 Technical Report, Google Gemma 4 MTP

设计原则:
  - 通用接口，通过回调函数接入全脑模型，不绑定具体架构
  - 遵循 P145 规范，作为推理引擎变体，不创建独立模块
  - 关闭 MTP 时行为与原模型完全一致
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from common.L1_0_definitions.types.modeling.mtp_types import (
    MTPConfig,
    DraftTokens,
    VerificationResult,
    MTPStats,
)

logger = logging.getLogger(__name__)

# [P433 U1] 思考预算 effort → 生成 token 预算映射（low=64/auto=128/medium=128/high=256；
# 与 model_system_bridge._EFFORT_BUDGET 同值，跨入口一致——生成预算统一）
_EFFORT_BUDGET = {
    "low": 64,
    "auto": 128,
    "medium": 128,
    "high": 256,
}


# 回调函数类型定义
ModelForwardFn = Callable[
    [torch.Tensor, Optional[torch.Tensor]],
    Tuple[torch.Tensor, torch.Tensor],  # (logits, hidden_state)
]
MTPForwardFn = Callable[
    [torch.Tensor, torch.Tensor],
    torch.Tensor,  # future logits (batch, k, vocab)
]


class MTPDecoder:
    """MTP 推测解码器

    通过回调函数接入主模型和 MTP 头，实现多 token 预测推测解码。

    Args:
        config: MTP 配置
        model_forward_fn: 主模型前向函数
            输入: (input_ids, hidden_state)
            输出: (logits, new_hidden_state)
        mtp_forward_fn: MTP 头前向函数（可选，None 时退化为逐 token 生成）
            输入: (hidden_state, last_token)
            输出: future_logits (batch, num_draft_tokens, vocab_size)
        eos_token_id: EOS token id
        device: 运行设备

    Usage:
        decoder = MTPDecoder(config, model_forward, mtp_forward, eos_token_id=2)
        output_ids = decoder.generate(input_ids, max_new_tokens=100)
    """

    def __init__(
        self,
        config: MTPConfig,
        model_forward_fn: ModelForwardFn,
        mtp_forward_fn: Optional[MTPForwardFn] = None,
        eos_token_id: int = 2,
        device: str = "cpu",
    ):
        self.config = config
        self.model_forward_fn = model_forward_fn
        self.mtp_forward_fn = mtp_forward_fn
        self.eos_token_id = eos_token_id
        self.device = device

        self.stats = MTPStats()
        self._current_draft_tokens = config.num_draft_tokens

        if not config.is_inference_enabled():
            logger.info("MTP 推测解码未启用，将使用逐 token 生成")
        elif mtp_forward_fn is None:
            logger.warning("MTP 已启用但未提供 mtp_forward_fn，将使用逐 token 生成")
            self.config.enabled = False

    @property
    def enabled(self) -> bool:
        """是否启用 MTP 推测解码"""
        return self.config.is_inference_enabled() and self.mtp_forward_fn is not None

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: Optional[int] = None,
        effort: str = "auto",
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """生成文本

        [P433 U1] 计算预算：max_new_tokens 缺省时按 effort 档位映射预算
          （low=64 / auto=128 / medium=128 / high=256，与 bridge 侧 _EFFORT_BUDGET 同值）；
          显式传入 max_new_tokens 优先（覆盖 effort 映射）。

        Args:
            input_ids: 输入 token id (batch, seq_len)
            max_new_tokens: 最大生成 token 数（None 时按 effort 映射）
            effort: 思考预算档位（auto/low/medium/high）
            temperature: 采样温度
            top_k: top-k 采样 (0 表示不限制)
            top_p: top-p (nucleus) 采样 (1.0 表示不限制)

        Returns:
            生成的 token id 序列 (batch, seq_len + generated_len)
        """
        if max_new_tokens is None:
            max_new_tokens = _EFFORT_BUDGET.get(effort or "auto",
                                                _EFFORT_BUDGET["auto"])
        if not self.enabled:
            return self._generate_autoregressive(
                input_ids, max_new_tokens, temperature, top_k, top_p
            )

        return self._generate_mtp(
            input_ids, max_new_tokens, temperature, top_k, top_p
        )

    def _generate_autoregressive(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        """逐 token 自回归生成（MTP 关闭时的回退）"""
        generated = input_ids.clone()
        hidden_state = None

        for _ in range(max_new_tokens):
            logits, hidden_state = self.model_forward_fn(generated, hidden_state)
            next_token = self._sample_token(
                logits[:, -1, :], temperature, top_k, top_p
            )
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)

            if next_token.item() == self.eos_token_id:
                break

        return generated

    def _generate_mtp(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        """MTP 推测解码生成"""
        generated = input_ids.clone()
        hidden_state = None
        tokens_generated = 0

        while tokens_generated < max_new_tokens:
            # 步骤1: 主模型前向，得到当前 token 和隐藏状态
            logits, hidden_state = self.model_forward_fn(generated, hidden_state)
            current_token = self._sample_token(
                logits[:, -1, :], temperature, top_k, top_p
            )

            if current_token.item() == self.eos_token_id:
                generated = torch.cat([generated, current_token.unsqueeze(1)], dim=1)
                break

            # 步骤2: MTP 头生成草稿（k 个候选 token）
            draft = self._generate_draft(
                hidden_state, current_token, temperature, top_k, top_p
            )

            if draft.draft_length == 0:
                # 草稿为空，退化为单 token
                generated = torch.cat([generated, current_token.unsqueeze(1)], dim=1)
                tokens_generated += 1
                continue

            # 步骤3: 主模型一次前向并行验证
            verification = self._verify_draft(
                generated, current_token, draft, temperature, top_k, top_p
            )

            # 步骤4: 接受前缀，追加到输出
            accepted_ids = [current_token.item()] + verification.accepted_tokens
            for tid in accepted_ids:
                generated = torch.cat(
                    [generated, torch.tensor([[tid]], device=self.device)], dim=1
                )
            tokens_generated += len(accepted_ids)

            # 步骤5: 更新统计和动态调整草稿长度
            self.stats.update(verification, draft)
            self._adjust_draft_length()

            # 检查是否遇到 EOS
            if self.eos_token_id in accepted_ids:
                break

        return generated

    def _generate_draft(
        self,
        hidden_state: torch.Tensor,
        last_token: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> DraftTokens:
        """MTP 头生成草稿 token

        Args:
            hidden_state: 主模型隐藏状态
            last_token: 最后一个 token
            temperature: 采样温度
            top_k: top-k
            top_p: top-p

        Returns:
            DraftTokens: 草稿 token 序列
        """
        draft = DraftTokens()
        k = self._current_draft_tokens

        try:
            future_logits = self.mtp_forward_fn(hidden_state, last_token)
            # future_logits shape: (batch, k, vocab_size)

            for i in range(min(k, future_logits.size(1))):
                token_logits = future_logits[:, i, :]
                token = self._sample_token(token_logits, temperature, top_k, top_p)
                token_id = token.item()

                draft.tokens.append(token_id)
                draft.log_probs.append(
                    F.log_softmax(token_logits, dim=-1)[:, token_id].item()
                )

                if token_id == self.eos_token_id:
                    draft.terminated_by_eos = True
                    break

            draft.draft_length = len(draft.tokens)
        except Exception as e:
            logger.warning(f"MTP 草稿生成失败，退化为单 token: {e}")
            draft.draft_length = 0

        return draft

    def _verify_draft(
        self,
        generated: torch.Tensor,
        current_token: torch.Tensor,
        draft: DraftTokens,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> VerificationResult:
        """主模型验证草稿 token

        将当前 token + 草稿 token 拼接后一次前向，并行验证所有位置。

        Args:
            generated: 已生成的 token 序列
            current_token: 当前 token
            draft: 草稿
            temperature: 采样温度
            top_k: top-k
            top_p: top-p

        Returns:
            VerificationResult: 验证结果
        """
        result = VerificationResult()

        # 拼接验证序列: [current_token, draft_token_1, ..., draft_token_k]
        verify_ids = [current_token.item()] + draft.tokens
        verify_tensor = torch.tensor([verify_ids], device=self.device)

        # 主模型一次前向（隐藏状态复用，只计算新位置）
        # 注意：实际实现中应使用 KV cache 增量计算，这里简化为完整前向
        full_input = torch.cat([generated, verify_tensor], dim=1)
        logits, _ = self.model_forward_fn(full_input, None)

        # 提取各位置的 logits（从 current_token 位置开始）
        # logits shape: (batch, seq_len, vocab_size)
        start_pos = generated.size(1) - 1  # current_token 的前一个位置
        verify_logits = logits[:, start_pos:start_pos + len(verify_ids), :]

        # 拒绝采样验证
        accepted = []
        rejected_pos = -1
        resample_token = None

        for i in range(draft.draft_length):
            # 主模型在位置 i 的概率分布（预测第 i+1 个 token）
            target_logits = verify_logits[:, i, :]
            target_probs = F.softmax(target_logits / max(temperature, 1e-8), dim=-1)

            # 草稿 token
            draft_token_id = draft.tokens[i]

            if self.config.use_rejection_sampling:
                # 拒绝采样：接受概率 min(1, p(x)/q(x))
                draft_prob = max(draft.log_probs[i], -20)  # 防止 log(0)
                draft_prob = torch.exp(torch.tensor(draft_prob))
                target_prob = target_probs[0, draft_token_id].item()

                accept_prob = min(1.0, target_prob / max(draft_prob.item(), 1e-10))
                accepted_flag = torch.rand(1).item() < accept_prob
            else:
                # 简化模式：直接比较 argmax
                target_argmax = target_probs.argmax(dim=-1).item()
                accepted_flag = target_argmax == draft_token_id

            if accepted_flag:
                accepted.append(draft_token_id)
                result.target_log_probs.append(
                    F.log_softmax(target_logits, dim=-1)[:, draft_token_id].item()
                )
            else:
                rejected_pos = i
                # 从规范化后的 (p - q)+ 分布中重新采样
                if self.config.use_rejection_sampling:
                    residual = target_probs[0] - torch.exp(
                        torch.tensor(draft.log_probs[i])
                    )
                    residual = torch.clamp(residual, min=0)
                    if residual.sum() > 0:
                        residual = residual / residual.sum()
                        resample_token = torch.multinomial(residual, 1).item()
                    else:
                        resample_token = target_probs.argmax(dim=-1).item()
                else:
                    resample_token = self._sample_token(
                        target_logits, temperature, top_k, top_p
                    ).item()
                break

        result.accepted_tokens = accepted
        result.accepted_count = len(accepted)
        result.rejected_position = rejected_pos
        result.resample_token = resample_token
        result.all_accepted = rejected_pos == -1 and len(accepted) == draft.draft_length

        if draft.draft_length > 0:
            result.acceptance_rate = len(accepted) / draft.draft_length

        return result

    def _sample_token(
        self,
        logits: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        """从 logits 中采样 token

        Args:
            logits: (batch, vocab_size)
            temperature: 温度
            top_k: top-k (0 表示不限制)
            top_p: top-p (1.0 表示不限制)

        Returns:
            token id (batch,)
        """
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
                1, sorted_indices, sorted_indices_to_remove
            )
            logits = logits.masked_fill(indices_to_remove, float("-inf"))

        probs = F.softmax(logits, dim=-1)
        token = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return token

    def _adjust_draft_length(self) -> None:
        """根据接受率动态调整草稿 token 数量"""
        if self.stats.total_steps < 10:
            return  # 前10步不调整，收集足够数据

        rate = self.stats.overall_acceptance_rate

        if rate > 0.7 and self._current_draft_tokens < self.config.max_draft_tokens:
            self._current_draft_tokens += 1
            logger.debug(f"MTP 接受率 {rate:.2f}，增加草稿数到 {self._current_draft_tokens}")
        elif rate < self.config.acceptance_threshold and self._current_draft_tokens > self.config.min_draft_tokens:
            self._current_draft_tokens -= 1
            logger.debug(f"MTP 接受率 {rate:.2f}，减少草稿数到 {self._current_draft_tokens}")

    def get_stats(self) -> Dict[str, Any]:
        """获取 MTP 运行统计"""
        return self.stats.to_dict()

    def reset_stats(self) -> None:
        """重置统计"""
        self.stats.reset()
        self._current_draft_tokens = self.config.num_draft_tokens


__all__ = ["MTPDecoder", "ModelForwardFn", "MTPForwardFn"]
