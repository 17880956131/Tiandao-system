# -*- coding: utf-8 -*-
"""自需求感知组件 — SelfDemandPerception

定位（P441 补充）：认知层有 resource_meter / consumption_audit /
training_quota 等分散能力，但无"任务→需求"统一映射——模型不知道自己
当前缺什么数据/资源/知识。本组件聚合：
  - 任务类型 + 状态 → 需求向量（数据/资源/知识三类需求）
  - demand_vector() 推理接口：当前任务缺什么（供资源分配/探索决策）
  - train_step 需求预测损失：与历史反馈对齐（需求标签监督）

约束：P373 五项接口；train_step 缺失输入零损失降级；需求空间固定维度。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("SelfDemandPerception")

# 需求空间固定维度（可扩展，但保持稳定以便推理消费方对齐）
DEMAND_DIM = 16
DEMAND_FIELDS = [
    "data", "resources", "knowledge",
    "data_long_text", "data_image", "data_sensor",
    "resource_quantum", "resource_local", "resource_model",
    "knowledge_causal", "knowledge_concept", "knowledge_calibration",
    "priority", "urgency", "novelty", "uncertainty",
]


class SelfDemandPerception(nn.Module):
    """自需求感知（认知层任务→需求统一映射）

    需求向量：DEMAND_DIM 维，前 3 维为聚合需求（data/resources/knowledge），
    其余为细分需求与优先级特征。推理消费方读取前 3 维决定资源分配。
    """

    def __init__(self, input_dim: int = 128, hidden_dim: int = 64,
                 demand_dim: int = DEMAND_DIM):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.demand_dim = int(demand_dim)
        self._task_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, demand_dim),
        )
        self._demand_head = nn.Linear(demand_dim, demand_dim)
        self._stats = {"inferences": 0, "trained_steps": 0,
                       "avg_demand": 0.0}

    # ── P373 五接口 ──
    def get_component_name(self) -> str:
        return "self_demand_perception"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(), enabled=True,
            learning_rate=1e-4, weight_decay=1e-5, freeze=False,
            grad_clip=1.0, loss_weight=1.0,
        )

    def get_default_train_config(self):
        """[P441] 协议4方法契约：默认训练配置"""
        return self.get_train_config()

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        feats = batch.get("task_features")
        targets = batch.get("demand_labels")
        if feats is None or targets is None or feats.numel() == 0:
            dev = self._first_dev()
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "missing_demand_input"})
        pred = self._demand_head(self._task_encoder(feats))
        loss = F.mse_loss(pred, targets.float().to(pred.device))
        self._stats["trained_steps"] += 1
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach()),
                     "demand_mean": float(pred.detach().mean())})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 推理接口 ──
    @torch.no_grad()
    def demand_vector(self, task_features: torch.Tensor) -> torch.Tensor:
        """任务特征 → 需求向量（未归一化，消费方按阈值决策）"""
        self.eval()
        vec = self._demand_head(self._task_encoder(task_features.float()))
        self._stats["inferences"] += 1
        self._stats["avg_demand"] = 0.9 * self._stats["avg_demand"] \
            + 0.1 * float(vec.mean().detach())
        return vec

    def aggregate_demand(self, demand_vec: torch.Tensor) -> Dict[str, float]:
        """需求向量 → 三类聚合需求（data/resources/knowledge）"""
        v = demand_vec.detach().cpu().float()
        return {
            "data": float(v[0].clamp(min=0)),
            "resources": float(v[1].clamp(min=0)),
            "knowledge": float(v[2].clamp(min=0)),
        }

    def demand_summary(self, demand_vec: torch.Tensor,
                       threshold: float = 0.3) -> List[str]:
        """按阈值输出缺失需求描述（供资源分配/好奇心探索消费）"""
        v = demand_vec.detach().cpu().float()
        missing = []
        for i, name in enumerate(DEMAND_FIELDS):
            if i < v.shape[0] and float(v[i]) >= float(threshold):
                missing.append(name)
        return missing

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)
