# -*- coding: utf-8 -*-
"""
P998 推理验算器组件（景观：可学习候选正确性判别）

统一计算图内两态：
- 训练态：batch["latent_state"]（候选表示）+ batch["labels"]（0/1 正确性）
  → BCE loss → 统一 backward/step（P145，由 WholeBrainTrainingEngine 调度）
- 推理态：verify_candidates(latent_repr) → verify_score（0-1），
  供推理决策流（train_inference_loop_engine）剪枝/选优/回溯

P0-2 防错规范：
- train_step 返回 TrainStepResult；loss 必须有 grad_fn（禁止返回 float）
- 标准 batch 键名（latent_state / labels / brain_state）；缺失输入降级为零梯度损失
- 跨步状态一律 detach；不共享有计算图张量
P373 接口规范：继承 BaseTrainableComponent，实现 get_component_name / train_step
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult


class InferenceVerifier(BaseTrainableComponent):
    """推理候选验算器：判别候选 token 序列表示的正确性（0-1 分数）。

    设计（P998 专项 / 规则Y 机械景观分层）：
    - 景观：本组件可训练，随统一计算图学习"候选对错"判别；
    - 机械：候选数/剪枝阈值/回溯轮数由配置钢印写死，不在此组件内。
    """

    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        # 候选表示编码 → 分数头（输入维度由装配方保证与语言引擎输出对齐）
        self.encoder = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, max(1, self.hidden_dim // 2)),
            nn.GELU(),
        )
        self.score_head = nn.Linear(max(1, self.hidden_dim // 2), 1)
        self._last_verify_score: Optional[float] = None

    def get_component_name(self) -> str:
        return "inference_verifier"

    # ── 前向核心 ──────────────────────────────────────────────
    def forward(self, candidate_repr: torch.Tensor) -> torch.Tensor:
        """候选表示 → 正确性概率 [*, 1]（sigmoid 后 squeeze 为 [*]）。"""
        h = self.encoder(candidate_repr)
        return torch.sigmoid(self.score_head(h)).squeeze(-1)

    # ── 训练态（统一图） ───────────────────────────────────────
    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """单步训练：判别候选正确性。

        batch 标准键：
            latent_state: [N, hidden_dim] 候选表示（必填，缺失则零梯度降级）
            labels:       [N] 0/1 正确性标签（必填）
            brain_state:  上下文（可选，当前版本不强制消费）
        """
        latent = batch.get("latent_state")
        labels = batch.get("labels")
        if latent is None or labels is None:
            # 降级：零梯度损失（有 grad_fn，不污染统一优化器）
            loss = 0.0 * sum(p.pow(2).sum() for p in self.parameters())
            return TrainStepResult(
                loss=loss,
                metrics={"verify_loss": 0.0, "verify_accuracy": 0.0, "degraded": True},
                auxiliary_losses={},
            )
        verify = self.forward(latent)
        labels_f = labels.float()
        loss = F.binary_cross_entropy(verify, labels_f)
        acc = ((verify > 0.5).float() == labels_f).float().mean().item()
        self._last_verify_score = float(verify.detach().mean().item())
        return TrainStepResult(
            loss=loss,
            metrics={"verify_loss": float(loss.item()), "verify_accuracy": acc},
            auxiliary_losses={},
        )

    # ── 推理态（决策流，无梯度） ───────────────────────────────
    def verify_candidates(self, candidate_repr: torch.Tensor) -> torch.Tensor:
        """推理态入口：候选正确性分数（0-1）。纯前向，不参与训练图。"""
        with torch.no_grad():
            return self.forward(candidate_repr)

    # ── 状态管理（P0-2：跨步状态 detach） ─────────────────────
    def get_state(self) -> Dict[str, Any]:
        return {"last_verify_score": self._last_verify_score}

    def set_state(self, state: Dict[str, Any]) -> None:
        self._last_verify_score = state.get("last_verify_score")
