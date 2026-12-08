# -*- coding: utf-8 -*-
"""MTP 多 Token 预测推测解码 — 类型定义（L1 定义层）

MTP (Multi-Token Prediction) 推测解码加速的纯数据类型，包含：
  - MTPConfig: MTP 配置
  - DraftTokens: 草稿 token 序列
  - VerificationResult: 验证结果
  - MTPStats: MTP 运行统计

参考: DeepSeek-V3 Technical Report, Google Gemma 4 MTP
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MTPConfig:
    """MTP 推测解码配置

    Attributes:
        enabled: 是否启用 MTP 推测解码
        num_draft_tokens: 每次草稿生成的候选 token 数量 (k)
        mtp_loss_weight: 训练时 MTP 损失权重 (λ)，0.0 表示关闭
        mtp_num_layers: MTP 头的 Transformer 层数，通常为 1
        acceptance_threshold: 接受率阈值，低于此值时动态减少草稿数量
        use_rejection_sampling: 是否使用拒绝采样保证无损
        max_draft_tokens: 最大草稿 token 数（动态调整上限）
        min_draft_tokens: 最小草稿 token 数（动态调整下限）
    """
    enabled: bool = False
    num_draft_tokens: int = 1
    mtp_loss_weight: float = 0.0
    mtp_num_layers: int = 1
    acceptance_threshold: float = 0.3
    use_rejection_sampling: bool = True
    max_draft_tokens: int = 4
    min_draft_tokens: int = 1

    def is_training_enabled(self) -> bool:
        """训练时是否启用 MTP 损失"""
        return self.mtp_loss_weight > 0.0

    def is_inference_enabled(self) -> bool:
        """推理时是否启用 MTP 推测解码"""
        return self.enabled and self.num_draft_tokens > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "num_draft_tokens": self.num_draft_tokens,
            "mtp_loss_weight": self.mtp_loss_weight,
            "mtp_num_layers": self.mtp_num_layers,
            "acceptance_threshold": self.acceptance_threshold,
            "use_rejection_sampling": self.use_rejection_sampling,
            "max_draft_tokens": self.max_draft_tokens,
            "min_draft_tokens": self.min_draft_tokens,
        }


@dataclass
class DraftTokens:
    """MTP 草稿 token 序列

    Attributes:
        tokens: 候选 token id 列表 (长度 k)
        log_probs: 每个候选 token 的对数概率 (长度 k)
        hidden_states: 草稿生成过程中的隐藏状态 (可选，用于验证)
        draft_length: 实际草稿长度 (可能小于 k，遇到 EOS 提前终止)
        terminated_by_eos: 是否因遇到 EOS 提前终止
    """
    tokens: List[int] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    hidden_states: Optional[Any] = None
    draft_length: int = 0
    terminated_by_eos: bool = False

    def __len__(self) -> int:
        return self.draft_length

    def __getitem__(self, idx: int) -> int:
        return self.tokens[idx]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tokens": self.tokens,
            "log_probs": self.log_probs,
            "draft_length": self.draft_length,
            "terminated_by_eos": self.terminated_by_eos,
        }


@dataclass
class VerificationResult:
    """MTP 验证结果

    Attributes:
        accepted_tokens: 被接受的 token id 列表
        accepted_count: 接受的 token 数量
        rejected_position: 第一个被拒绝的位置 (-1 表示全部接受)
        acceptance_rate: 接受率 (accepted_count / draft_length)
        target_log_probs: 主模型在各位置的对数概率
        resample_token: 被拒绝位置重新采样的 token (如果有)
        all_accepted: 是否全部接受
    """
    accepted_tokens: List[int] = field(default_factory=list)
    accepted_count: int = 0
    rejected_position: int = -1
    acceptance_rate: float = 0.0
    target_log_probs: List[float] = field(default_factory=list)
    resample_token: Optional[int] = None
    all_accepted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted_tokens": self.accepted_tokens,
            "accepted_count": self.accepted_count,
            "rejected_position": self.rejected_position,
            "acceptance_rate": self.acceptance_rate,
            "all_accepted": self.all_accepted,
        }


@dataclass
class MTPStats:
    """MTP 运行统计

    Attributes:
        total_steps: 总推测解码步数
        total_tokens_generated: 总生成 token 数
        total_tokens_accepted: 总接受 token 数
        total_draft_tokens: 总草稿 token 数
        overall_acceptance_rate: 总体接受率
        num_full_accepts: 全部接受的步数
        num_partial_accepts: 部分接受的步数
        num_zero_accepts: 零接受的步数
        avg_tokens_per_step: 平均每步生成 token 数
        speedup_ratio: 加速比 (相对于逐 token 生成)
    """
    total_steps: int = 0
    total_tokens_generated: int = 0
    total_tokens_accepted: int = 0
    total_draft_tokens: int = 0
    overall_acceptance_rate: float = 0.0
    num_full_accepts: int = 0
    num_partial_accepts: int = 0
    num_zero_accepts: int = 0
    avg_tokens_per_step: float = 0.0
    speedup_ratio: float = 1.0

    def update(self, verification: VerificationResult, draft: DraftTokens) -> None:
        """更新统计

        Args:
            verification: 验证结果
            draft: 草稿
        """
        self.total_steps += 1
        self.total_draft_tokens += draft.draft_length
        self.total_tokens_accepted += verification.accepted_count
        self.total_tokens_generated += verification.accepted_count + (
            1 if verification.resample_token is not None else 0
        )

        if verification.all_accepted:
            self.num_full_accepts += 1
        elif verification.accepted_count > 0:
            self.num_partial_accepts += 1
        else:
            self.num_zero_accepts += 1

        if self.total_steps > 0:
            self.avg_tokens_per_step = (
                self.total_tokens_generated / self.total_steps
            )
            self.overall_acceptance_rate = (
                self.total_tokens_accepted / max(self.total_draft_tokens, 1)
            )
            # 加速比估算：每步生成 avg_tokens 个 token，相对于 1 token/步
            self.speedup_ratio = self.avg_tokens_per_step

    def reset(self) -> None:
        """重置统计"""
        self.total_steps = 0
        self.total_tokens_generated = 0
        self.total_tokens_accepted = 0
        self.total_draft_tokens = 0
        self.overall_acceptance_rate = 0.0
        self.num_full_accepts = 0
        self.num_partial_accepts = 0
        self.num_zero_accepts = 0
        self.avg_tokens_per_step = 0.0
        self.speedup_ratio = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "total_tokens_generated": self.total_tokens_generated,
            "total_tokens_accepted": self.total_tokens_accepted,
            "total_draft_tokens": self.total_draft_tokens,
            "overall_acceptance_rate": round(self.overall_acceptance_rate, 4),
            "num_full_accepts": self.num_full_accepts,
            "num_partial_accepts": self.num_partial_accepts,
            "num_zero_accepts": self.num_zero_accepts,
            "avg_tokens_per_step": round(self.avg_tokens_per_step, 4),
            "speedup_ratio": round(self.speedup_ratio, 4),
        }


__all__ = [
    "MTPConfig",
    "DraftTokens",
    "VerificationResult",
    "MTPStats",
]
