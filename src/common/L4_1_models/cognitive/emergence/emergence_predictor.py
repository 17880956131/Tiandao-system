# -*- coding: utf-8 -*-
# [P430 A5] 群体涌现预测层（《基地》心理史学「群体统计预测」吸收）
# 功能：从多组件/多脑区输出特征预测「协同涌现」——不预测单个组件，预测多组件输出
#       的统计一致性（涌现度：一致→高涌现，发散→低涌现）。
# 训练目标（自监督）：
#   目标涌现度 = 1 / (1 + 特征间方差) ∈ (0,1]：多源特征越一致，涌现度越高
#   损失 = MSE(预测涌现度, 目标涌现度) —— 让预测头学会从多源统计推断协同状态
# 推理接口：predict(features_list) → 涌现度分数
# 标准五项接口（P373），get_train_config 返回 ComponentTrainConfig。
# 创建：2026-09-30

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent, TrainStepResult
from common.L1_0_definitions.trainer_types import ComponentTrainConfig
import logging
_logger = logging.getLogger(__name__)


class EmergencePredictor(BaseTrainableComponent, BaseModule):
    """群体涌现预测头（[P430 A5]）。

    Args:
        input_dim: 单源特征维度（多源 concat 后送入 MLP）
        hidden_dim: 隐藏维度
        source_keys: batch 中候选多源键（按存在性取用）
        n_sources: 最大源数（不足时零填充）
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 64,
        source_keys: Optional[List[str]] = None,
        n_sources: int = 4,
        **kwargs,
    ):
        BaseTrainableComponent.__init__(self)
        BaseModule.__init__(self, name="EmergencePredictor", **kwargs)

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.source_keys = source_keys or [
            "visual_features", "audio_features", "brain_state", "world_state",
        ]
        self.n_sources = max(2, int(n_sources))

        # [P430 修复-实际数据] 共享投影器（所有源共用一个 Linear）：
        # 维度对齐不引入随机权重差异——源间方差只反映输入真实一致性。
        # 此前每 key 一个 aligners：同一语义经不同随机权重投影后相关性≈0 → 高一致性锚点失效。
        self.aligner = nn.Linear(int(input_dim), self.hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim * self.n_sources, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    # ── 标准五项接口 ──

    def get_component_name(self) -> str:
        return "emergence_predictor"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="emergence_predictor",
            learning_rate=1e-3,
            weight_decay=1e-5,
            max_grad_norm=1.0,
        )

    def get_trainable_params(self):
        return list(self.parameters())

    def _collect_sources(self, batch: dict) -> List[torch.Tensor]:
        srcs = []
        for key in self.source_keys:
            x = batch.get(key)
            if x is None:
                continue
            if not torch.is_tensor(x):
                try:
                    x = torch.as_tensor(x, dtype=torch.float32)
                except Exception as e:  # noqa: BLE001
                    _logger.warning("_collect_sources 执行失败: %s", e)
                    continue
            x = x.float()
            if x.dim() > 2:
                x = x.reshape(x.shape[0], -1)
            if x.shape[-1] != self.input_dim:
                # [P714] 维度不足补齐（slice 对短向量无效曾致 aligner matmul 撞层）
                if x.shape[-1] < self.input_dim:
                    _pad = torch.zeros(
                        x.shape[0], self.input_dim - x.shape[-1],
                        device=x.device, dtype=x.dtype,
                    )
                    x = torch.cat([x, _pad], dim=-1)
                else:
                    x = x[..., :self.input_dim]
            srcs.append(self.aligner(x))
        return srcs

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """自监督涌现度预测训练。不足 2 源 → 零损失跳过。

        [P430 修复-实际数据] 增加高/低一致性自监督锚点：
        真实 batch 的源间一致性为主样本，另构造「同一语义 4 份微扰=高一致」「独立发散=低一致」
        两个锚点一起 MSE 校准 → head 学到 var→涌现度单调映射（避免只在单一分布上校准导致泛化失败）。
        """
        srcs = self._collect_sources(batch)
        if len(srcs) < 2:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"emergence_predictor_loss": 0.0, "active_sources": len(srcs)},
            )

        device = srcs[0].device

        def _logits_var(aligned_list: list) -> tuple:
            """投影源列表 → (涌现度 logits[B], 源间方差[B])。"""
            al = list(aligned_list)
            if al:
                # [P714] 批维统一：源张量批大小可能不一致（brain_state (1,H) vs tactile (4,H)），
                # cat/stack 前以最大批维为基准扩展（此前 "Expected size 4 but got size 1" 崩）
                _B0 = max(s.shape[0] for s in al)
                al = [s if s.shape[0] == _B0 else s[:1].expand(_B0, -1) for s in al]
            while len(al) < self.n_sources:
                al.append(torch.zeros_like(al[0]))
            feats = torch.cat(al, dim=-1)  # [B, H*N]
            logits = self.head(feats).squeeze(-1)  # [B] logits（BCE 数值稳定，饱和区梯度不消失）
            stacked = torch.stack([s for s in al if s.shape == al[0].shape], dim=0)  # [N,B,H]
            var = stacked.var(dim=0).mean(dim=-1)  # [B] 源间方差（一致→小）
            return logits, var

        # 主样本：真实 batch 源间一致性
        logits, var = _logits_var(srcs)
        target = 1.0 / (1.0 + var)

        # [P430 修复-实际数据] 锚点用「同一原始语义 N 份微扰」（共享投影 → 源间方差只反映真实一致性）
        raw_key = next((k for k in self.source_keys if batch.get(k) is not None), None)
        if raw_key is not None:
            xraw = batch[raw_key].float()
            if xraw.dim() > 2:
                xraw = xraw.reshape(xraw.shape[0], -1)
            if xraw.shape[-1] != self.input_dim:
                # [P714] 维度不足补齐（slice 对短向量无效曾致 matmul 撞层）
                if xraw.shape[-1] < self.input_dim:
                    _pad = torch.zeros(
                        xraw.shape[0], self.input_dim - xraw.shape[-1],
                        device=xraw.device, dtype=xraw.dtype,
                    )
                    xraw = torch.cat([xraw, _pad], dim=-1)
                else:
                    xraw = xraw[..., :self.input_dim]
            n_anchor = min(self.n_sources, 4)
            # 锚点1：高一致视图（同一语义 + 微扰 → 投影后相近 → 涌现度≈1）
            hi_raw = [xraw + torch.randn_like(xraw) * 0.02 for _ in range(n_anchor)]
            hi_aligned = [self.aligner(f) for f in hi_raw]
            logits_hi, var_hi = _logits_var(hi_aligned)
            # 锚点2：低一致视图（独立发散信号 → 涌现度≈0）
            lo_raw = [torch.randn_like(xraw) for _ in range(n_anchor)]
            lo_aligned = [self.aligner(f) for f in lo_raw]
            logits_lo, var_lo = _logits_var(lo_aligned)
        else:
            logits_hi = logits_lo = None
            var_hi = var_lo = None

        # [P430 修复-实际数据] BCEWithLogits：sigmoid 饱和区梯度 = σ(x)-target 仍强，
        # 避免 MSE 在饱和区梯度消失导致 head 输出永远停在 0 附近
        loss = F.binary_cross_entropy_with_logits(logits, target)
        if logits_hi is not None:
            loss = (loss
                    + F.binary_cross_entropy_with_logits(logits_hi, 1.0 / (1.0 + var_hi))
                    + F.binary_cross_entropy_with_logits(logits_lo, 1.0 / (1.0 + var_lo))) / 3.0
        return TrainStepResult(
            loss=loss,
            metrics={
                "emergence_predictor_loss": float(loss.item()),
                "active_sources": len([s for s in srcs if s.any()]),
                "mean_emergence": float(target.mean().item()),
                "anchor_hi_target": float((1.0 / (1.0 + var_hi)).mean().item()) if var_hi is not None else 0.0,
                "anchor_lo_target": float((1.0 / (1.0 + var_lo)).mean().item()) if var_lo is not None else 0.0,
            },
        )

    # ── 推理接口 ──

    def predict(self, features: List[torch.Tensor]) -> torch.Tensor:
        """输入多源特征列表 → 涌现度分数（0-1）。"""
        if not features:
            return torch.tensor(0.0)
        aligned = [self.aligner(f) for f in features]
        while len(aligned) < self.n_sources:
            aligned.append(torch.zeros_like(aligned[0]))
        feats = torch.cat(aligned, dim=-1)
        return torch.sigmoid(self.head(feats)).squeeze(-1)
