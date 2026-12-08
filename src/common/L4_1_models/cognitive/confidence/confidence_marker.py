# -*- coding: utf-8 -*-
# [P430 A16] 认知边界标注（《索拉里斯星》海洋智能体「认知范式不相容」吸收）
# 功能：元认知层——对输入特征打「范式相符度/置信度」标。
#       超出已知范式的信号标注为低置信并降级处理（不强行解释，防高置信幻觉）。
# 训练目标（自监督校准）：
#   置信度目标 = 1 / (1 + 特征内方差) ∈ (0,1]：特征越稳定（低噪声）→ 越符合已知范式
#   损失 = BCE(预测置信度, 目标)
# 推理接口：mark(feature) → 置信度 + 边界标记（< threshold → out_of_distribution）
# 标准五项接口（P373），get_train_config 返回 ComponentTrainConfig。
# 创建：2026-09-30

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent, TrainStepResult
from common.L1_0_definitions.trainer_types import ComponentTrainConfig
import logging
_logger = logging.getLogger(__name__)


class ConfidenceMarker(BaseTrainableComponent, BaseModule):
    """认知边界标注头（[P430 A16]）。

    Args:
        input_dim: 输入特征维度
        boundary_threshold: 低置信边界（默认 0.5：低于此标记为 out-of-distribution）
        input_keys: batch 中候选特征键（取第一个存在者）
    """

    def __init__(
        self,
        input_dim: int = 128,
        boundary_threshold: float = 0.5,
        input_keys: Optional[list] = None,
        **kwargs,
    ):
        BaseTrainableComponent.__init__(self)
        BaseModule.__init__(self, name="ConfidenceMarker", **kwargs)

        self.input_dim = int(input_dim)
        self.boundary_threshold = float(boundary_threshold)
        self.input_keys = input_keys or ["visual_features", "audio_features", "brain_state"]

        self.head = nn.Sequential(
            nn.Linear(self.input_dim * 2, 32),  # [P430 修复-实际数据] 输入 = 均值 + log方差双统计
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        # [P430 修复-实际数据] 特征方差基（EMA）：把目标映射到相对尺度，
        # 使「熟悉（接近训练分布）→ 高置信(>0.5)」而非 1/(1+var) 的绝对尺度（熟悉也只能到 0.3）。
        self._var_base: Optional[float] = None

    # ── 标准五项接口 ──

    def get_component_name(self) -> str:
        return "confidence_marker"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="confidence_marker",
            learning_rate=1e-3,
            weight_decay=1e-5,
            max_grad_norm=1.0,
        )

    def get_trainable_params(self):
        return list(self.parameters())

    def _stat(self, x: torch.Tensor) -> torch.Tensor:
        """[P430 修复-实际数据] 统计特征 = 均值 + log1p(跨样本方差)（head 输入含散布信息，
        使「目标=批次方差」与「输入」建立可学关系）。x: [B, D]。
        单样本（B=1）用总体方差 correction=0，避免自由度 0 → nan。"""
        m = x.mean(dim=0, keepdim=True)                       # [1, D] 中心
        v = x.var(dim=0, correction=1 if x.shape[0] > 1 else 0).log1p().unsqueeze(0)  # [1, D]
        return torch.cat([m, v], dim=-1)                      # [1, 2D]

    def _pick(self, batch: dict) -> Optional[torch.Tensor]:
        for key in self.input_keys:
            x = batch.get(key)
            if x is not None:
                if not torch.is_tensor(x):
                    try:
                        x = torch.as_tensor(x, dtype=torch.float32)
                    except Exception as e:  # noqa: BLE001
                        _logger.warning("_pick 执行失败: %s", e)
                        continue
                x = x.float()
                if x.dim() > 2:
                    x = x.reshape(x.shape[0], -1)
                if x.shape[-1] != self.input_dim:
                    x = x[..., :self.input_dim]
                return x
        return None

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """自监督置信度校准训练。无可用特征键 → 零损失跳过。"""
        x = self._pick(batch)
        if x is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"confidence_marker_loss": 0.0},
            )

        conf = torch.sigmoid(self.head(self._stat(x))).squeeze()

        # 自监督目标：置信度 = 1/(1+相对方差)（接近训练分布的熟悉特征 → 高置信 >0.5；
        # 远超基线的陌生特征 → 低置信 <0.5）。var_base 为训练分布特征方差的 EMA 参照。
        if x.dim() >= 2:
            var = x.var(dim=-1).mean()
        else:
            var = x.var()
        if self._var_base is None:
            self._var_base = float(var)
        else:
            self._var_base = 0.95 * self._var_base + 0.05 * float(var)
        base = max(1e-6, 2.0 * self._var_base)
        target = (1.0 / (1.0 + var / base)).clamp(0.05, 0.95)

        # [P430 修复-实际数据] 陌生高方差锚点：3× 放大特征（方差≈9×）→ 目标≈0，
        # 让 head 在训练阶段就见过「高方差→低置信」样本（避免对陌生输入外推不足）
        x_ood = x * 3.0
        var_ood = x_ood.var(dim=-1).mean() if x_ood.dim() >= 2 else x_ood.var()
        target_ood = (1.0 / (1.0 + var_ood / base)).clamp(0.05, 0.95)
        target_ood_t = torch.tensor(float(target_ood), device=x.device)
        target_t = torch.tensor(float(target), device=x.device)
        conf_ood = torch.sigmoid(self.head(self._stat(x_ood))).squeeze()
        loss = 0.5 * F.mse_loss(conf, target_t) + 0.5 * F.mse_loss(conf_ood, target_ood_t)
        return TrainStepResult(
            loss=loss,
            metrics={
                "confidence_marker_loss": float(loss.item()),
                "predicted_confidence": float(conf.item()),
                "target_confidence": float(target.item()),
                "ood_target": float(target_ood.item()),
                "ood_confidence": float(conf_ood.item()),
            },
        )

    # ── 推理接口 ──

    def mark(self, feature: torch.Tensor) -> dict:
        """返回置信度与边界标记。"""
        x = feature.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)  # [D] → [1, D]
        if x.dim() > 2:
            x = x.reshape(x.shape[0], -1)
        if x.shape[-1] != self.input_dim:
            x = x[..., :self.input_dim]
        conf = float(torch.sigmoid(self.head(self._stat(x))).squeeze().item())
        return {
            "confidence": conf,
            "within_boundary": conf >= self.boundary_threshold,
            "boundary_threshold": self.boundary_threshold,
        }
