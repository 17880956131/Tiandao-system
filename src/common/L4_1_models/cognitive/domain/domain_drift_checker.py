# -*- coding: utf-8 -*-
# [P430 A15 仿真-真实双域校验/域漂移检测] 统一计算图组件（2026-09-30）
# 设计：仿真域（想象画布/可微画笔产出的预测表征）与真实域（感知输入表征）交叉校验：
#      - sim_proj / real_proj：双域投影到共享度量空间
#      - drift = ||sim_proj(sim) - real_proj(real)||²（域漂移量）
#      - 训练：拉近同语义 仿真-真实 对（一致性 MSE）+ 漂移超阈值时降级惩罚
#      - 推理：check_drift(sim, real, threshold) → (drift, fallback_real 布尔)，
#              偏差过大 → 降级回真实域（与 A2 校验锚联动，显式化域漂移检测）
# 约束：P373 五项接口；自监督；任一域缺输入零损失降级；独立推理接口。
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple

from common.L3_0_base import BaseModule
from common.L1_0_definitions.trainer_types import TrainStepResult


class DomainDriftChecker(nn.Module, BaseModule):
    """仿真-真实双域校验组件（域漂移检测 + 降级决策）。

    - sim_proj / real_proj: 双域投影（input_dim → 64 共享空间）
    - drift_threshold: 漂移阈值（默认 1.0），推理时超阈 → fallback_real=True
    - train_step loss = MSE(sim_proj(sim), real_proj(real)) + 超阈可微惩罚（同图优化拉近双域）
    - 输入：batch 中 sim_features（仿真域）/ visual_features（真实域）成对
    """

    def __init__(self, input_dim: int = 128, proj_dim: int = 64,
                 drift_threshold: float = 1.0, align_weight: float = 1.0):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        self.input_dim = input_dim
        self.proj_dim = proj_dim
        self.drift_threshold = float(drift_threshold)
        self.align_weight = float(align_weight)

        self.sim_proj = nn.Sequential(nn.Linear(input_dim, proj_dim), nn.GELU())
        self.real_proj = nn.Sequential(nn.Linear(input_dim, proj_dim), nn.GELU())
        self._stats = {"drift_mean": 0.0, "fallback_count": 0, "aligned_steps": 0}

    # ── P373 五项接口 ──
    def get_component_name(self) -> str:
        return "domain_drift_checker"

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

    # ── 漂移度量 ──
    def drift(self, sim: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        """域漂移量：共享空间内 仿真预测表征 vs 真实输入表征 的欧氏距离。"""
        return F.mse_loss(self.sim_proj(sim), self.real_proj(real))

    # ── P373 train_step ──
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        sim = batch.get("sim_features")
        real = batch.get("visual_features")
        if real is None:
            real = batch.get("brain_state")
        if sim is None or real is None or sim.numel() == 0 or real.numel() == 0:
            dev = self._first_dev()
            return TrainStepResult(loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                                   metrics={"loss": 0.0, "skipped": "missing_domain"})
        if sim.shape[-1] != real.shape[-1]:
            # 维度不一致：真实域维度不足时零损失降级（避免伪造仿真域）
            return TrainStepResult(loss=torch.zeros(1, device=sim.device, requires_grad=True) * 0.0,
                                   metrics={"loss": 0.0, "skipped": "dim_mismatch"})
        drift = self.drift(sim, real)
        # 超阈可微惩罚：漂移超过阈值时额外施压拉近双域（同图优化）
        over = F.relu(drift - self.drift_threshold)
        loss = self.align_weight * drift + 2.0 * over
        self._stats["aligned_steps"] += 1
        self._stats["drift_mean"] = 0.9 * self._stats["drift_mean"] + 0.1 * float(drift.detach())
        return TrainStepResult(loss=loss,
                               metrics={"loss": float(loss.detach()),
                                        "drift": float(drift.detach())})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 推理接口 ──
    def check_drift(self, sim: torch.Tensor, real: torch.Tensor,
                    threshold: Optional[float] = None) -> Dict[str, Any]:
        """域漂移校验：返回漂移量与降级决策（偏差过大 → fallback_real=True）。"""
        th = self.drift_threshold if threshold is None else float(threshold)
        with torch.no_grad():
            d = float(self.drift(sim, real))
            fallback = d > th
            if fallback:
                self._stats["fallback_count"] += 1
            return {"drift": d, "threshold": th, "fallback_real": fallback}

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)
