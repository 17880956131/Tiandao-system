# -*- coding: utf-8 -*-
"""
损失计算器 — 从 UnifiedSingularTrainer 中提取的损失计算职责

负责: 语言模型损失、对比学习损失、重建损失、记忆权重等
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L2_0_tools.exception_handler import ExceptionHandler

_logger = logging.getLogger("LossComputer")


class LossComputer(ToolBase):
    """损失计算器 — 专注损失计算"""

    def __init__(
        self,
        device: str = "cpu",
        contrastive_temperature: float = 0.07,
        lm_criterion: Optional[nn.Module] = None,
        recon_criterion: Optional[nn.Module] = None,
    ):
        self.device = device
        self.contrastive_temperature = contrastive_temperature
        self.lm_criterion = lm_criterion
        self.recon_criterion = recon_criterion
        self._eh = ExceptionHandler.skip_on_error(_logger, "LossComputer")

        # 记忆权重追踪
        self._token_freq: Dict[str, int] = {}
        self._total_tokens_seen: int = 0

    # ── 语言模型损失 ──

    @staticmethod
    def compute_lm_loss(
        lm_criterion: nn.Module,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """计算语言模型交叉熵损失"""
        return lm_criterion(logits, targets.reshape(-1))

    # ── 对比学习损失 ──

    def compute_contrastive_loss(
        self,
        embedding: nn.Module,
        lstm_out: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """序列级对比损失：原视图 vs 增强视图"""
        bs, sl, dim = lstm_out.size()
        if bs < 2:
            return torch.tensor(0.0, device=self.device)

        h_pooled = lstm_out.mean(dim=1)

        drop_mask = torch.rand(bs, sl, 1, device=self.device) > 0.15
        keep_count = drop_mask.float().sum(dim=1).clamp(min=1)
        h_aug = (lstm_out * drop_mask).sum(dim=1) / keep_count

        sim = F.cosine_similarity(
            h_pooled.unsqueeze(1), h_aug.unsqueeze(0), dim=2)

        labels = torch.arange(bs, device=self.device)
        return F.cross_entropy(sim / self.contrastive_temperature, labels)

    def compute_token_contrastive_loss(
        self,
        embedding: nn.Module,
        tok_ids: torch.Tensor,
        pad_token_id: int,
    ) -> torch.Tensor:
        """Token 级对比损失"""
        emb = embedding(tok_ids)
        bs, sl = emb.size(0), emb.size(1)

        flat_emb = emb.reshape(-1, emb.size(-1))
        flat_ids = tok_ids.reshape(-1)

        valid = flat_ids != pad_token_id
        flat_emb = flat_emb[valid]
        flat_ids = flat_ids[valid]
        if flat_emb.size(0) < 2:
            return torch.tensor(0.0, device=self.device)

        flat_emb = F.normalize(flat_emb, dim=1)

        sim = flat_emb @ flat_emb.T
        sim = sim / self.contrastive_temperature

        pos_mask = (flat_ids.unsqueeze(0) == flat_ids.unsqueeze(1)).float()
        pos_mask.fill_diagonal_(0.0)

        pos_sum = pos_mask.sum()
        if pos_sum < 1:
            return torch.tensor(0.0, device=self.device)

        exp_sim = sim.exp()
        neg_mask = (flat_ids.unsqueeze(0) != flat_ids.unsqueeze(1)).float()

        pos_loss = -(
            pos_mask * (sim - (pos_mask * exp_sim + neg_mask * exp_sim + 1e-9).log())
        ).sum() / pos_sum

        return pos_loss

    def compute_pairwise_contrastive(
        self,
        embedding: nn.Module,
        tok_a: torch.Tensor,
        tok_b: torch.Tensor,
    ) -> torch.Tensor:
        """序列对之间的对比损失"""
        emb_a = embedding(tok_a).mean(dim=1)
        emb_b = embedding(tok_b).mean(dim=1)

        sim = F.cosine_similarity(
            emb_a.unsqueeze(1), emb_b.unsqueeze(0), dim=2)

        labels = torch.arange(sim.size(0), device=self.device)
        return F.cross_entropy(sim / self.contrastive_temperature, labels)

    # ── 重建损失 ──

    @staticmethod
    def compute_reconstruction_loss(
        reconstruction_head: nn.Module,
        lstm_out: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """计算重建损失（从 LSTM 输出重建输入 token）"""
        h = lstm_out.mean(dim=1)
        recon_logits = reconstruction_head(h)
        return F.cross_entropy(recon_logits, token_ids[:, 0])

    # ── 记忆权重 ──

    def memory_weight(self, texts: List[str]) -> List[float]:
        """计算基于出现频率的记忆权重，高频样本权重衰减"""
        weights = []
        for text in texts:
            key = text.lower() if text else ""
            freq = self._token_freq.get(key, 0)
            w = max(0.05, 1.0 / (1.0 + freq ** 0.5))
            weights.append(w)
            self._token_freq[key] = freq + 1
        return weights

    def update_frequencies(self, freq_dict: Dict[str, int]) -> None:
        """从检查点恢复频率数据"""
        self._token_freq.update(freq_dict)
