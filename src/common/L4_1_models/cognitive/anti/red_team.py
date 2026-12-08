# -*- coding: utf-8 -*-
# [P430 A13 对抗训练/红队回路] 统一计算图红队组件（2026-09-30）
# 设计：可学习微扰生成器（对感知特征生成对抗扰动 δ，替代手工 FGSM）→ 难例 x_adv；
#      一致性 loss 拉近 原始样本与对抗样本 的表征（鲁棒性训练）；
#      δ 范数正则：小扰动大干扰（对抗有效性），epsilon 钳制（不破坏数据语义）。
#      红队查询接口：generate_adversarial(x, eps) → 对抗难例（供感知/想象组件训练流消费）。
# 约束：P373 五项接口；自监督；缺输入零损失降级；独立推理接口。
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any

from common.L3_0_base import BaseModule
from common.L1_0_definitions.trainer_types import TrainStepResult


class AdversarialRedTeam(nn.Module, BaseModule):
    """对抗训练/红队回路组件：生成对抗难例并做鲁棒性一致性训练。

    - generator: Linear(input_dim→64)→GELU→Linear(64→input_dim)，输出候选扰动方向
    - consistency_head: 共享表征投影（x 与 x_adv 映射到同一空间比较）
    - train_step loss = ||proj(x) - proj(x+δ)||² + λ·||δ||²  （一致性 + 扰动代价）
    - 扰动钳制：δ = clamp(δ, -eps, eps)（难例仍保留数据语义，不破坏分布）
    - 自监督：无外部标签，直接以"原始特征"为鲁棒性锚点
    """

    def __init__(self, input_dim: int = 128, hidden_dim: int = 64,
                 epsilon: float = 0.3, lam: float = 0.05,
                 adv_steps: int = 2):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.epsilon = float(epsilon)
        self.lam = float(lam)
        self.adv_steps = max(1, int(adv_steps))

        self.generator = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )
        self.consistency_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self._stats = {"adv_samples": 0, "mean_perturb": 0.0, "mean_consistency": 0.0}

    # ── P373 五项接口 ──
    def get_component_name(self) -> str:
        return "adversarial_red_team"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(), enabled=True,
            learning_rate=1e-4, weight_decay=1e-5, freeze=False,
            grad_clip=1.0, loss_weight=1.0,
        )

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    # ── 对抗难例生成（红队查询，可训练路径） ──
    def generate_adversarial(self, x: torch.Tensor,
                             eps: Optional[float] = None) -> torch.Tensor:
        """生成对抗难例：δ = clamp(g(x), -eps, eps)；x_adv = x + δ（保留语义的强扰动）。"""
        eps = self.epsilon if eps is None else float(eps)
        delta = self.generator(x)
        delta = torch.clamp(delta, -eps, eps)
        return (x + delta).detach()

    def _adversarial_loss(self, x: torch.Tensor) -> torch.Tensor:
        """鲁棒性一致性 loss：原始与对抗样本表征一致（对抗训练核心）。"""
        delta = torch.clamp(self.generator(x), -self.epsilon, self.epsilon)
        x_adv = x + delta
        z = self.consistency_head(x)
        z_adv = self.consistency_head(x_adv)
        consistency = F.mse_loss(z, z_adv)
        perturb_cost = delta.square().mean()          # 小扰动代价
        return consistency + self.lam * perturb_cost, float(delta.abs().mean().detach())

    # ── P373 train_step ──
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        x = batch.get("visual_features")
        if x is None:
            x = batch.get("brain_state")
        if x is None or x.numel() == 0:
            dev = self._first_dev()
            return TrainStepResult(loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                                   metrics={"loss": 0.0, "skipped": "no_input"})
        loss, mean_delta = self._adversarial_loss(x)
        self._stats["adv_samples"] += 1
        self._stats["mean_perturb"] = 0.9 * self._stats["mean_perturb"] + 0.1 * mean_delta
        self._stats["mean_consistency"] = 0.9 * self._stats["mean_consistency"] + 0.1 * float(loss.detach())
        return TrainStepResult(loss=loss,
                               metrics={"loss": float(loss.detach()),
                                        "mean_perturb": mean_delta})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 推理接口 ──
    def red_team_probe(self, x: torch.Tensor,
                       eps: Optional[float] = None) -> Dict[str, torch.Tensor]:
        """红队探针：返回对抗样本与其表征一致性（鲁棒性度量）。"""
        with torch.no_grad():
            x_adv = self.generate_adversarial(x, eps)
            z, z_adv = self.consistency_head(x), self.consistency_head(x_adv)
            return {"adversarial": x_adv,
                    "consistency": float(F.mse_loss(z, z_adv).detach()),
                    "perturb_norm": float((x_adv - x).abs().mean().detach())}

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)
