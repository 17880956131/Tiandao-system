# -*- coding: utf-8 -*-
"""
[P512 二期·深度接线] HypothesisReasoner — 因果推理脑区假设消费组件

把 MultiHypothesisWorldModel 的"待验证假设集"接入因果推理脑区：
- 复用 CausalReasoningNetwork.forward 对每个假设做因果评估（不重写因果推理）
- 假设间的因果结论分歧大 → 该假设最需要验证（开放问题驱动）
- 结合原始置信度，输出 per-hypothesis 验证优先级 + 验证动作建议

闭环契约（供上游/下游）：
  MultiHypothesisWorldModel.rank_hypotheses
    → {ranked_samples, confidences, verification_tags}
  HypothesisReasoner.prioritize_hypotheses
    → {priorities, actions, reasons}   # 因果验证优先级(0-1)
    → 交由系统/上层调度"加传感器/移动探测/询问"验证

设计原则：
- 继承 BaseTrainableComponent（P373 推荐基类）
- 复用 CausalReasoningNetwork（规则F：不重复实现因果推理）
- 纯新增组件，不改 CausalReasoningNetwork 现有接口
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult, ComponentTrainConfig
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
import logging
_logger = logging.getLogger(__name__)


class HypothesisReasoner(BaseTrainableComponent):
    """因果推理脑区假设消费组件 — 把模糊感知假设接入因果评估，输出验证优先级

    priority_head: latent → 验证优先级(0-1)
    因果分歧:  对每个假设用 CausalReasoningNetwork.forward 评估因果强度，
               假设间因果结论分歧大 → 该假设最需验证
    优先级 = 0.5·归一化因果分歧 + 0.5·(1 - 置信度)
    """

    _tiandao_meta = {
        "name": "hypothesis_reasoner",
        "brain_region": "reasoning",
        "brain_function": "推理 — 消费多假设世界模型的待验证假设，输出因果验证优先级",
        "capabilities": ["hypothesis_prioritization", "causal_evaluation", "open_question_driven"],
        "call_site": "loss_compute",
        "call_method": "__call__",
        "call_interval": 1,
        "priority": 75,
        "pyramid_direction": "up",
        "target_system": "reasoning_system",
        "requires": ["multi_hypothesis_world_model", "causal_reasoning"],
    }

    def __init__(self, latent_dim: int = 128, hidden_dim: int = 128,
                 causal_input_dim: int = 256, divergence_weight: float = 0.5):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.divergence_weight = float(divergence_weight)

        # 验证优先级头：假设 latent → 验证优先级(0-1)
        self.priority_head = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
            nn.Sigmoid(),
        )
        # 延迟复用 CausalReasoningNetwork（规则F：不重写因果推理）
        self._causal: Optional[Any] = None

    def _get_causal(self) -> Optional[Any]:
        """获取 CausalReasoningNetwork（复用，不重复实现）"""
        if self._causal is None:
            try:
                from common.L4_1_models.reasoning_attention_trainable import (
                    CausalReasoningNetwork)
                self._causal = CausalReasoningNetwork(
                    input_dim=self.latent_dim, hidden_dim=self.hidden_dim)
            except Exception as e:
                _logger.warning("_get_causal 执行失败: %s", e)
                self._causal = None
        return self._causal

    def _causal_divergence(self, samples: torch.Tensor) -> torch.Tensor:
        """假设间因果结论分歧度：用因果网络评估每个假设，分歧大→最需验证

        Args:
            samples: (n, B, latent_dim)
        Returns:
            divergence: (n, B)，值越大说明该假设与其它假设因果结论越不一致
        """
        causal = self._get_causal()
        n, B, L = samples.shape
        if causal is None:
            # 降级：用假设相对均值的偏离作为分歧度代理
            return (samples - samples.mean(dim=0, keepdim=True)).pow(2).mean(dim=-1)
        with torch.no_grad():
            flat = samples.reshape(n * B, L)
            try:
                out = causal.forward(flat)
                strengths = out["causal_strengths"]            # (n*B, n_pair)
                strengths = strengths.reshape(n, B, -1).mean(dim=-1)  # (n, B) 每假设平均因果强度
            except Exception as e:
                _logger.warning("_causal_divergence 执行失败: %s", e)
                return (samples - samples.mean(dim=0, keepdim=True)).pow(2).mean(dim=-1)
        # 每假设相对其它假设平均因果强度的偏离 → 分歧度 (n, B)
        return (strengths - strengths.mean(dim=0, keepdim=True)).pow(2)

    def prioritize_hypotheses(self, hypotheses: Dict[str, torch.Tensor],
                              raw_confidence: Optional[torch.Tensor] = None
                              ) -> Dict[str, Any]:
        """消费假设集，输出 per-hypothesis 因果验证优先级 + 动作建议

        Args:
            hypotheses: {"ranked_samples": (n,B,latent), "confidences": (n,B),
                          "verification_tags": [str]}（来自 MultiHypothesisWorldModel）
            raw_confidence: 可选，上游原始置信度 (n,B)；缺省用 hypotheses["confidences"]
        Returns:
            {"priorities": (n,B) 0-1, "actions": [str], "reasons": [str]}
        """
        samples = hypotheses.get("ranked_samples", hypotheses.get("samples"))
        if samples is None:
            raise ValueError("hypotheses 缺少 ranked_samples/samples")
        if samples.dim() != 3:
            raise ValueError(f"samples 应为 (n,B,latent)，got {tuple(samples.shape)}")
        n, B, L = samples.shape
        if L != self.latent_dim:
            raise ValueError(f"假设 latent 维度 {L} != latent_dim {self.latent_dim}")

        if raw_confidence is not None:
            conf = raw_confidence
        else:
            conf = hypotheses.get("confidences")
            if conf is None:
                conf = torch.ones(n, B, device=samples.device) * 0.5
        # 因果分歧度
        divergence = self._causal_divergence(samples)                # (n, B)
        # 归一化分歧到 (0,1)
        d_norm = divergence / (divergence.max(dim=0, keepdim=True).values + 1e-6)
        # 优先级：因果分歧大 / 置信度低 → 优先级高
        priorities = self.divergence_weight * d_norm + (1 - self.divergence_weight) * (1 - conf)
        priorities = torch.clamp(priorities, 0.0, 1.0)

        mean_p = priorities.mean(dim=1)                              # (n,)
        order = torch.argsort(mean_p, descending=True)
        tags = hypotheses.get("verification_tags")
        actions, reasons = [], []
        for i in order.tolist():
            p = float(mean_p[i].detach())
            tag = tags[i] if tags else ("verify" if p > 0.5 else "accept")
            if tag == "verify" or p > 0.5:
                actions.append("加传感器/移动探测/询问验证")
                reasons.append(f"因果分歧高(priority={p:.2f})，结论不确定，须验证")
            else:
                actions.append("可作结论依据")
                reasons.append(f"因果一致且置信度高(priority={p:.2f})")
        return {
            "priorities": priorities,
            "ordered_indices": order,
            "actions": actions,
            "reasons": reasons,
            "n_verify": sum(1 for t in tags if t == "verify") if tags else int(
                (mean_p > 0.5).sum().item()),
        }

    # ── TrainableComponent 接口（P373） ──

    def get_component_name(self) -> str:
        return "hypothesis_reasoner"

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(name=self.get_component_name())

    def get_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="hypothesis_reasoner",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            loss_weight=0.2,
            max_grad_norm=1.0,
        )

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """训练：priority_head 逼近目标优先级（基于因果分歧+不确定性的自监督目标）"""
        hypotheses = batch.get("hypotheses")
        samples = None if hypotheses is None else hypotheses.get("ranked_samples", hypotheses.get("samples"))
        if samples is None:
            # P0-2/L8：缺 hypotheses 领域键 → 零损失降级（带 grad_fn，不打断主循环）
            dev = next(self.parameters(), torch.zeros(())).device
            loss = torch.zeros(1, requires_grad=True, device=dev) * 0.0
            return TrainStepResult(
                loss=loss,
                metrics={"loss": 0.0, "degraded": 1.0, "note": "missing hypotheses/ranked_samples key"},
                auxiliary_losses={},
            )
        samples = samples.float()
        if samples.dim() != 3:
            raise ValueError(f"samples 应为 (n,B,latent)，got {tuple(samples.shape)}")
        n, B, L = samples.shape

        conf = hypotheses.get("confidences")
        if conf is None:
            conf = torch.ones(n, B, device=samples.device) * 0.5

        # 目标优先级：因果分歧 + (1-置信度)
        with torch.no_grad():
            divergence = self._causal_divergence(samples)
            d_norm = divergence / (divergence.max(dim=0, keepdim=True).values + 1e-6)
            target = torch.clamp(
                self.divergence_weight * d_norm + (1 - self.divergence_weight) * (1 - conf),
                0.0, 1.0)

        pred = self.priority_head(samples).squeeze(-1)               # (n, B)
        loss = F.mse_loss(pred, target)
        metrics = {
            "priority_loss": float(loss.detach()),
            "n_verify": int((target.mean(dim=1) > 0.5).sum().item()),
        }
        return TrainStepResult(
            loss=loss, metrics=metrics, auxiliary_losses={})
