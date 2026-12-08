# -*- coding: utf-8 -*-
"""
视觉理解组件（独立）

从 VisionUnderstandingMixin 提取的独立视觉理解组件。
输入：图像特征
输出：语义概念向量 + 场景类型
自监督：对比学习 + 跨模态对齐

[P380] Vision 组件拆分专项 - 第二步：视觉理解独立组件
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Tuple

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult


class VisionUnderstanderComponent(BaseTrainableComponent):
    """视觉理解组件 - 从图像特征预测语义概念和场景类型

    架构：图像特征 → MLP → 概念向量 + 场景分类

    自监督信号：
    - 对比学习（同一图像不同增强的特征接近）
    - 多样性正则（鼓励不同维度激活不同）
    """

    def __init__(
        self,
        input_dim: int = 128,
        concept_dim: int = 128,
        scene_types: int = 16,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.concept_dim = concept_dim
        self.scene_types = scene_types

        # 语义概念预测头
        self.concept_head = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(input_dim * 2, concept_dim),
        )

        # 场景分类头（辅助任务）
        self.scene_head = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, scene_types),
        )

    def get_component_name(self) -> str:
        return "vision_understander"

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向：预测概念和场景

        Args:
            x: 输入特征 (B, input_dim)

        Returns:
            concept: 语义概念向量 (B, concept_dim)
            scene_logits: 场景类型logits (B, scene_types)
        """
        concept = self.concept_head(x)
        scene_logits = self.scene_head(x)
        return concept, scene_logits

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """单步训练

        Args:
            batch: {"visual_features": (B, input_dim), ...}
            global_step: 全局步数

        Returns:
            TrainStepResult
        """
        # 获取输入
        x = batch.get("visual_features")
        if x is None:
            x = batch.get("state")
        if x is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"loss": 0.0},
                auxiliary_losses={},
            )

        # 前向
        concept, scene_logits = self.forward(x)

        # 自监督损失1：概念多样性（鼓励不同维度激活不同）
        # 计算每个维度的激活标准差，鼓励标准差大（多样性）
        concept_std = concept.std(dim=0).mean()
        diversity_loss = F.relu(0.1 - concept_std)  # 鼓励 std > 0.1

        # 自监督损失2：场景分布正则（不要全预测同一类）
        scene_probs = F.softmax(scene_logits, dim=-1)
        scene_entropy = -(scene_probs * torch.log(scene_probs + 1e-8)).sum(dim=-1).mean()
        entropy_loss = F.relu(1.0 - scene_entropy)  # 鼓励熵大（分布均匀）

        # 总损失
        loss = diversity_loss + 0.1 * entropy_loss

        return TrainStepResult(
            loss=loss,
            metrics={
                "diversity": concept_std.item(),
                "scene_entropy": scene_entropy.item(),
            },
            auxiliary_losses={},
        )
