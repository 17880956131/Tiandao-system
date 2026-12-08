# -*- coding: utf-8 -*-
"""
[P512 二期] MultiHypothesisWorldModel — 多假设世界模型（消费 wifi_csi 假设 latent）

目标：把 WiFi 模糊感知产生的多假设 latent（WiFiCsiComponent.predict_hypotheses）
作为世界模型条件输入，做**随机预测（MC 采样）**，输出未来 N 个假设场景 latent
+ 显式不确定性，并对假设做**验证优先级排序**（低置信度假设 → 标记为"待验证开放问题"）。

闭环（文档 §八 第 1/2/3 点）：
  WiFiCsiComponent 假设 latent ──► MultiHypothesisWorldModel ──► 未来假设集 + 置信度
                                                                   │
                                                                   ▼
                                              rank_hypotheses：低置信度→待验证（开放问题驱动）

设计原则：
- 继承 BaseTrainableComponent（P373 推荐基类，自动获得统一状态协议）
- 随机预测（stochastic prediction）替代单点预测，显式建模不确定性
- 禁止无验证闭环的"自我清晰化"幻觉堆积：不确定性以置信度/待验证标签显式呈现
- 不改权威基类 BaseWorldModel / 废弃 WorldModelBase，独立变体，配置驱动

参考：WiFiCsiComponent（一期）、BaseTrainableComponent 协议（P373/P368）
"""
from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult, ComponentTrainConfig
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent


class MultiHypothesisWorldModel(BaseTrainableComponent):
    """多假设世界模型 — 消费 wifi_csi 假设 latent，随机预测未来假设集

    encoder:  融合 CSI 假设 latent + 当前世界状态 → context h
    dynamics: h → 未来假设分布 (future_mu / future_logvar)，MC 采样 N 个未来假设
    predictor: 未来假设 → 预测下一状态（自监督）
    验证:      rank_hypotheses 按置信度排序，低置信度假设标记为"待验证开放问题"
    """

    _tiandao_meta = {
        "name": "multi_hypothesis_world_model",
        "brain_region": "world_model",
        "brain_function": "世界模型 — 消费模糊感知假设，随机预测未来多假设场景",
        "capabilities": ["multi_hypothesis_prediction", "uncertainty", "hypothesis_ranking"],
        "call_site": "loss_compute",
        "call_method": "__call__",
        "call_interval": 1,
        "priority": 76,
        "pyramid_direction": "up",
        "target_system": "world_model_system",
        "requires": ["wifi_csi", "causal_reasoning"],
    }

    def __init__(self, latent_dim: int = 128, state_dim: int = 128,
                 hidden_dim: int = 256, n_hypotheses: int = 8,
                 kl_weight: float = 0.001, sensory_unc_weight: float = 0.5):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_hypotheses = int(n_hypotheses)
        self.kl_weight = float(kl_weight)
        # 感知不确定性传导权重：wifi logvar 越大的输入，注入到未来不确定性的偏移越大
        self.sensory_unc_weight = float(sensory_unc_weight)

        # 条件编码：CSI 假设 latent + 世界状态 → context
        self.csi_proj = nn.Sequential(nn.Linear(self.latent_dim, self.hidden_dim), nn.ReLU())
        self.state_proj = nn.Sequential(nn.Linear(self.state_dim, self.hidden_dim), nn.ReLU())
        # 随机动力学头：context → 未来假设分布（mu / logvar）
        self.dynamics_head = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, 2 * self.latent_dim),
        )
        # 状态预测器：未来假设 → 下一状态
        self.state_predictor = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.state_dim),
        )

    # ── 编码 / 随机动力学核心 ──

    def encode_context(self, csi_latent: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """融合 CSI 假设 latent 与当前世界状态 → context h"""
        h_csi = self.csi_proj(csi_latent)
        h_state = self.state_proj(state)
        return torch.cat([h_csi, h_state], dim=-1)

    def future_distribution(self, context: torch.Tensor):
        """context → 未来假设分布 (future_mu, future_logvar)"""
        h = self.dynamics_head(context)
        future_mu, future_logvar = h.chunk(2, dim=-1)
        return future_mu, future_logvar

    def _inject_sensory_uncertainty(self, future_logvar: torch.Tensor,
                                    csi_logvar: torch.Tensor | None) -> torch.Tensor:
        """把感知不确定性（wifi logvar）注入未来不确定性

        感知越模糊（wifi logvar 大）→ 未来 logvar 偏移越大 → 置信度越低。
        以对数偏移叠加，避免直接放大导致数值不稳定；csi_logvar 为 None 时不注入。
        """
        if csi_logvar is None:
            return future_logvar
        csi_logvar = csi_logvar.float()
        if csi_logvar.dim() == 1:
            csi_logvar = csi_logvar.unsqueeze(0)
        # 感知方差聚合先验 (B,1)：exp(logvar) 均值 → 不确定度标量
        sensor_unc = torch.exp(csi_logvar).mean(dim=-1, keepdim=True)   # (B,1)
        return future_logvar + torch.log1p(sensor_unc * self.sensory_unc_weight)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, csi_latent: torch.Tensor, state: torch.Tensor,
                csi_logvar: torch.Tensor | None = None):
        """前向：未来假设分布 + 一次采样 → 预测下一状态"""
        context = self.encode_context(csi_latent, state)
        future_mu, future_logvar = self.future_distribution(context)
        future_logvar = self._inject_sensory_uncertainty(future_logvar, csi_logvar)
        z_future = self.reparameterize(future_mu, future_logvar)
        pred_next_state = self.state_predictor(z_future)
        return pred_next_state, future_mu, future_logvar, z_future

    # ── 多假设场景预测（供推理消费） ──

    def predict_scenarios(self, csi_latent: torch.Tensor, state: torch.Tensor,
                          csi_logvar: torch.Tensor | None = None,
                          n: int | None = None) -> Dict[str, torch.Tensor]:
        """输出 n 个未来场景假设 latent + 置信度（诚实不确定性）

        csi_logvar: 可选，上游感知不确定性（wifi logvar），用于传导模糊程度。
        Returns:
            {"future_mu","future_logvar","samples","confidence","predicted_next_state"}
            samples: (n, B, latent)；confidence: (B,) 方差大→置信度低, (0,1)
        """
        n = int(n) if n is not None else self.n_hypotheses
        context = self.encode_context(csi_latent, state)
        future_mu, future_logvar = self.future_distribution(context)
        future_logvar = self._inject_sensory_uncertainty(future_logvar, csi_logvar)
        samples = torch.stack(
            [self.reparameterize(future_mu, future_logvar) for _ in range(n)], dim=0)
        uncertainty = torch.exp(future_logvar).mean(dim=-1)
        confidence = 1.0 / (1.0 + uncertainty)                      # 方差大→置信度低
        pred_next = self.state_predictor(future_mu)                 # 最可信预测
        return {"future_mu": future_mu, "future_logvar": future_logvar,
                "samples": samples, "confidence": confidence,
                "predicted_next_state": pred_next}

    def rank_hypotheses(self, csi_latent: torch.Tensor, state: torch.Tensor,
                        csi_logvar: torch.Tensor | None = None,
                        n: int | None = None,
                        verify_threshold: float = 0.5) -> Dict[str, Any]:
        """消费假设集，按置信度排序，标记待验证假设（开放问题驱动）

        逐样本置信度基于与最可信假设(μ)的偏离：越偏离→越不可信→待验证。
        csi_logvar: 可选，感知不确定性（wifi logvar）——注入后采样方差变大，
                    模糊输入 → 假设更分散 → 更多待验证（不确定性端到端传导）。
        低置信度假设标记为 verify（开放问题），驱动系统"加传感器/移动探测/询问"验证，
        而非自信断言——杜绝无反馈"自我清晰化"幻觉堆积。
        """
        n = int(n) if n is not None else self.n_hypotheses
        context = self.encode_context(csi_latent, state)
        future_mu, future_logvar = self.future_distribution(context)
        future_logvar = self._inject_sensory_uncertainty(future_logvar, csi_logvar)
        samples = torch.stack(
            [self.reparameterize(future_mu, future_logvar) for _ in range(n)], dim=0)
        # 逐样本置信度：距 μ 越远越不可信
        dist = (samples - future_mu).pow(2).mean(dim=-1)             # (n, B)
        conf = 1.0 / (1.0 + dist)
        # 置信度降序排序（每样本跨 batch 平均后排序）
        mean_conf = conf.mean(dim=1)                                  # (n,)
        order = torch.argsort(mean_conf, descending=True)
        sorted_conf = conf[order]
        tags = ["verify" if c < verify_threshold else "accept" for c in mean_conf[order].tolist()]
        suggestions = ["加传感器/移动探测/询问验证" if t == "verify" else "可信，可作结论依据"
                       for t in tags]
        return {
            "ranked_samples": samples[order],
            "confidences": sorted_conf,
            "verification_tags": tags,
            "suggestions": suggestions,
            "n_verify": sum(1 for t in tags if t == "verify"),
            "mean_confidence": float(mean_conf.mean().detach()),
        }

    # ── TrainableComponent 接口（P373） ──

    def get_component_name(self) -> str:
        return "multi_hypothesis_world_model"

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(name=self.get_component_name())

    def get_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="multi_hypothesis_world_model",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            loss_weight=0.5,
            max_grad_norm=1.0,
        )

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """多假设世界模型训练步：未来状态预测 + KL 正则（不自 backward）"""
        csi = batch.get("csi_hypothesis")
        if csi is None:
            csi = batch.get("wifi_csi_latent")
        if csi is None:
            csi = batch.get("wifi_csi")
        state = batch.get("world_state")
        if state is None:
            state = batch.get("state")
        if state is None:
            state = batch.get("brain_state")
        if csi is None:
            # P0-2/L8：缺 csi 领域键（wifi CSI 未接入）→ 零损失降级（带 grad_fn，不打断主循环）
            dev = next(self.parameters(), torch.zeros(())).device
            loss = torch.zeros(1, requires_grad=True, device=dev) * 0.0
            return TrainStepResult(
                loss=loss,
                metrics={"loss": 0.0, "degraded": 1.0,
                         "note": "missing csi_hypothesis/wifi_csi_latent/wifi_csi"},
                auxiliary_losses={},
            )

        csi = csi.float()
        state = state.float()
        if csi.dim() == 1:
            csi = csi.unsqueeze(0)
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if csi.size(-1) != self.latent_dim:
            raise ValueError(f"csi_hypothesis 维度 {csi.size(-1)} != latent_dim {self.latent_dim}")

        # 感知不确定性传导：batch 可选携带 wifi logvar（键 csi_logvar / wifi_csi_logvar）
        csi_logvar = batch.get("csi_logvar")
        if csi_logvar is None:
            csi_logvar = batch.get("wifi_csi_logvar")

        # 对齐 state 维度
        if state.size(-1) < self.state_dim:
            state = F.pad(state, (0, self.state_dim - state.size(-1)))
        elif state.size(-1) > self.state_dim:
            state = state[..., :self.state_dim]

        pred_next, future_mu, future_logvar, _z = self.forward(csi, state, csi_logvar)
        next_state_target = batch.get("next_state", state + torch.randn_like(state) * 0.05)
        next_state_loss = F.mse_loss(pred_next, next_state_target.float())
        kl_loss = -0.5 * torch.mean(1 + future_logvar - future_mu.pow(2) - future_logvar.exp())
        total = next_state_loss + self.kl_weight * kl_loss

        metrics = {
            "next_state_loss": float(next_state_loss.detach()),
            "kl_loss": float(kl_loss.detach()),
            "confidence": float((1.0 / (1.0 + future_logvar.exp().mean(dim=-1))).detach().mean()),
        }
        return TrainStepResult(
            loss=total,
            metrics=metrics,
            auxiliary_losses={"kl": self.kl_weight * kl_loss},
        )
