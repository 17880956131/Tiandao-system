# -*- coding: utf-8 -*-
# [P430 A3] 跨模态统一 token 投影层（《三体》智子「高维展开」吸收）
# 功能：把多模态输入（视觉/听觉/脑状态/想象 latent）投影到统一 token 空间——
#       SharedVisionBackbone 已实现单模态视觉 token 化（P428 P5），本组件推广为跨模态共享表征。
# 训练目标（自监督，无需外部标签）：
#   1) 跨模态一致性：各模态投影后成对距离最小（同一语义不同模态 → 同一 token 区域）
#   2) 单位范数约束：token 归一化，防投影坍缩
# 推理接口：encode(batch) → 统一 token 序列（多模态 concat），供下游组件消费。
# 标准五项接口（P373），get_train_config 返回 ComponentTrainConfig（引擎消费 max_grad_norm）。
# 创建：2026-09-30

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent, TrainStepResult
from common.L1_0_definitions.trainer_types import ComponentTrainConfig
import logging
_logger = logging.getLogger(__name__)


class CrossModalTokenizer(BaseTrainableComponent, BaseModule):
    """跨模态统一 token 投影层（[P430 A3]）。

    Args:
        modality_dims: {batch键: 输入维度}，默认覆盖 visual_features/audio_features/brain_state
        token_dim: 统一 token 维度
        consistency_weight: 跨模态一致性损失权重
        use_normalize: token 单位范数约束（防坍缩）
    """

    def __init__(
        self,
        modality_dims: Optional[Dict[str, int]] = None,
        token_dim: int = 64,
        consistency_weight: float = 1.0,
        use_normalize: bool = True,
        **kwargs,
    ):
        BaseTrainableComponent.__init__(self)
        BaseModule.__init__(self, name="CrossModalTokenizer", **kwargs)

        self.modality_dims = modality_dims or {
            "visual_features": 128,
            "audio_features": 128,
            "brain_state": 128,
        }
        self.token_dim = int(token_dim)
        self.consistency_weight = float(consistency_weight)
        self.use_normalize = bool(use_normalize)

        self.projectors = nn.ModuleDict({
            key: nn.Linear(dim, self.token_dim)
            for key, dim in self.modality_dims.items()
        })

    # ── TrainableComponent 标准五项接口 ──

    def get_component_name(self) -> str:
        return "cross_modal_tokenizer"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="cross_modal_tokenizer",
            learning_rate=1e-3,
            weight_decay=1e-5,
            max_grad_norm=1.0,
        )

    def get_trainable_params(self):
        return list(self.parameters())

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """跨模态一致性自监督训练。batch 至少含 2 个已注册模态键，否则零损失跳过。"""
        tokens: Dict[str, torch.Tensor] = {}
        for key, proj in self.projectors.items():
            x = batch.get(key)
            if x is None:
                continue
            if not torch.is_tensor(x):
                try:
                    x = torch.as_tensor(x, dtype=torch.float32)
                except Exception as e:  # noqa: BLE001
                    _logger.error("train_step 执行失败: %s", e)
                    continue
            x = x.float()
            if x.dim() > 2:
                x = x.reshape(x.shape[0], -1)
            if x.shape[-1] != proj.in_features:
                # [P714] 维度不足补齐（slice 对短向量无效曾致 matmul 撞层；与 cerebellum 同模式修复）
                if x.shape[-1] < proj.in_features:
                    _pad = torch.zeros(
                        x.shape[0], proj.in_features - x.shape[-1],
                        device=x.device, dtype=x.dtype,
                    )
                    x = torch.cat([x, _pad], dim=-1)
                else:
                    x = x[..., :proj.in_features]
            tok = proj(x)
            if self.use_normalize:
                tok = F.normalize(tok, dim=-1)
            tokens[key] = tok

        if len(tokens) < 2:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"cross_modal_consistency_loss": 0.0, "active_modalities": 0},
            )

        # 跨模态一致性：成对 MSE（投影空间对齐）
        keys = list(tokens.keys())
        pairs = [(i, j) for i in range(len(keys)) for j in range(i + 1, len(keys))]
        loss = torch.tensor(0.0, device=tokens[keys[0]].device)
        for i, j in pairs:
            loss = loss + F.mse_loss(tokens[keys[i]], tokens[keys[j]])
        loss = loss * self.consistency_weight / max(1, len(pairs))

        return TrainStepResult(
            loss=loss,
            metrics={
                "cross_modal_consistency_loss": float(loss.item()),
                "active_modalities": len(keys),
                "pairs": len(pairs),
            },
        )

    # ── 推理接口 ──

    def encode(self, batch: dict) -> Optional[torch.Tensor]:
        """返回统一 token 序列（多模态 concat，[B, N*D]）。无输入返回 None。"""
        tokens = []
        for key, proj in self.projectors.items():
            x = batch.get(key)
            if x is None:
                continue
            x = x.float()
            if x.dim() > 2:
                x = x.reshape(x.shape[0], -1)
            if x.shape[-1] != proj.in_features:
                # [P714] 维度不足补齐（slice 对短向量无效曾致 matmul 撞层；与 cerebellum 同模式修复）
                if x.shape[-1] < proj.in_features:
                    _pad = torch.zeros(
                        x.shape[0], proj.in_features - x.shape[-1],
                        device=x.device, dtype=x.dtype,
                    )
                    x = torch.cat([x, _pad], dim=-1)
                else:
                    x = x[..., :proj.in_features]
            tok = proj(x)
            if self.use_normalize:
                tok = F.normalize(tok, dim=-1)
            tokens.append(tok)
        if not tokens:
            return None
        return torch.cat(tokens, dim=-1)
