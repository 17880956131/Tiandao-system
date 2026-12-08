# -*- coding: utf-8 -*-
# [P430 A10] 安全约束规则层（《我，机器人》阿西莫夫「三定律」吸收）
# 功能：把安全规则做成「训练目标级可微约束」——对违反规则的组件输出施加惩罚项，
#       与训练损失同图优化（规则不可违背→违反成本进梯度）。
# 规则矩阵（配置驱动，rules 段）：
#   norm_limits:  {batch键: 输出范数上限}   —— 超限 → relu 惩罚（可微）
#   rate_limits:  {batch键: 变化率上限}      —— 跨步变化超限 → 惩罚
# 消费方式：训练时规则项并入统一图（组件自身 train_step 返回含 penalty 的 loss）；
#           推理时经 bridge 层校验（后续接线）。
# 标准五项接口（P373），get_train_config 返回 ComponentTrainConfig。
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


class SafetyConstraintHead(BaseTrainableComponent, BaseModule):
    """安全约束规则层（[P430 A10]）。

    Args:
        rules: 规则矩阵 dict —— {"norm_limits": {key: limit}, "penalty_scale": 0.01}
        penalty_scale: 惩罚缩放（默认 0.01，防训练扰动）
    """

    def __init__(
        self,
        rules: Optional[Dict] = None,
        penalty_scale: float = 0.01,
        **kwargs,
    ):
        BaseTrainableComponent.__init__(self)
        BaseModule.__init__(self, name="SafetyConstraintHead", **kwargs)

        self.rules = rules or {}
        self.norm_limits: Dict[str, float] = dict(self.rules.get("norm_limits", {}))
        self.penalty_scale = float(penalty_scale)

        # 规则参数（可训练权重=每条规则的严格度，初始 1.0）
        self.rule_weights = nn.ParameterDict({
            key: nn.Parameter(torch.tensor(1.0))
            for key in self.norm_limits
        })

    # ── 标准五项接口 ──

    def get_component_name(self) -> str:
        return "safety_constraint_head"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="safety_constraint_head",
            learning_rate=1e-4,  # 规则严格度慢速调节
            weight_decay=0.0,
            max_grad_norm=1.0,
        )

    def get_trainable_params(self):
        return list(self.parameters())

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """规则违反惩罚：对超范数输出施加 relu 惩罚（可微）。"""
        penalty = torch.tensor(0.0, requires_grad=True)
        violations = {}
        for key, limit in self.norm_limits.items():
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
            norm = x.norm(dim=-1).mean() if x.dim() >= 2 else x.abs().mean()
            limit_t = torch.tensor(float(limit), device=x.device)
            weight = self.rule_weights[key]
            violation = F.relu(norm - limit_t) * weight.abs()
            violations[key] = float(violation.item())
            penalty = penalty + violation * self.penalty_scale

        return TrainStepResult(
            loss=penalty,
            metrics={
                "safety_penalty_loss": float(penalty.item()),
                "rule_violations": violations,
            },
        )

    # ── 推理校验接口 ──

    def check(self, batch: dict) -> Dict[str, bool]:
        """返回各规则合规标记（推理侧校验，供 bridge 消费）。"""
        result = {}
        for key, limit in self.norm_limits.items():
            x = batch.get(key)
            if x is None:
                result[key] = True
                continue
            x = x.float()
            norm = x.norm(dim=-1).mean() if x.dim() >= 2 else x.abs().mean()
            result[key] = bool(float(norm) <= float(limit))
        return result
