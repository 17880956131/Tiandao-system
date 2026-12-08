# -*- coding: utf-8 -*-
"""P302: 视觉理解Mixin — 语义概念/场景描述头
从零训练，对比学习/跨模态对齐，不引入第三方权重
"""
from __future__ import annotations
import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("VisionUnderstandingMixin")


class VisionUnderstandingMixin:
    """视觉理解头Mixin — 从共享编码器特征预测语义概念

    架构：编码器特征 → 全局池化 → MLP → 概念向量
    自监督信号：对比学习（同一图像不同增强的特征接近）+ 跨模态对齐
    """

    def _init_understanding_head(
        self,
        encoder_channels: int = 64,
        concept_dim: int = 256,
        understanding_enabled: bool = True,
    ):
        """初始化视觉理解头

        Args:
            encoder_channels: 编码器输出通道数
            concept_dim: 语义概念向量维度
            understanding_enabled: 是否启用理解头
        """
        self._understanding_enabled = understanding_enabled
        if not understanding_enabled:
            logger.info("[P302] 视觉理解头未启用")
            return

        # 语义概念预测头
        self.concept_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局池化 (B, C, 1, 1)
            nn.Flatten(),  # (B, C)
            nn.Linear(encoder_channels, encoder_channels * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(encoder_channels * 2, concept_dim),
        )

        # 场景分类头（辅助任务，场景类型预测）
        self.scene_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(encoder_channels, encoder_channels),
            nn.GELU(),
            nn.Linear(encoder_channels, 16),  # 16种场景类型
        )

        self._concept_dim = concept_dim
        logger.info(
            "[P302] 视觉理解头初始化: channels=%d, concept_dim=%d",
            encoder_channels, concept_dim,
        )

    def predict_concept(
        self, encoder_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """从编码器特征预测语义概念和场景类型

        Args:
            encoder_features: 编码器特征 (B, C, H, W)

        Returns:
            concept: 语义概念向量 (B, concept_dim)
            scene_logits: 场景类型logits (B, 16)
        """
        if not getattr(self, "_understanding_enabled", False):
            B = encoder_features.shape[0]
            device = encoder_features.device
            return (
                torch.zeros(B, self._concept_dim, device=device),
                torch.zeros(B, 16, device=device),
            )

        concept = self.concept_head(encoder_features)  # (B, concept_dim)
        scene_logits = self.scene_head(encoder_features)  # (B, 16)
        return concept, scene_logits

    def compute_understanding_loss(
        self,
        concept: torch.Tensor,
        scene_logits: torch.Tensor,
        encoder_features: torch.Tensor,
        augmented_features: Optional[torch.Tensor] = None,
        text_embedding: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """计算视觉理解损失（对比学习+跨模态对齐）

        Args:
            concept: 预测概念向量 (B, concept_dim)
            scene_logits: 场景logits (B, 16)
            encoder_features: 原始编码器特征
            augmented_features: 增强图像的编码器特征（用于对比学习）
            text_embedding: 对应文本描述的向量（用于跨模态对齐）

        Returns:
            loss_dict: 包含contrastive_loss, alignment_loss, total_loss
        """
        if not getattr(self, "_understanding_enabled", False):
            return {"total_loss": torch.tensor(0.0, device=concept.device)}

        total_loss = torch.tensor(0.0, device=concept.device)
        loss_dict = {}

        # 1. 对比学习损失：同一图像不同增强的特征应接近
        if augmented_features is not None:
            concept_aug, _ = self.predict_concept(augmented_features)
            # InfoNCE损失（简化版：余弦相似度）
            concept_norm = F.normalize(concept, dim=-1)
            concept_aug_norm = F.normalize(concept_aug, dim=-1)
            pos_sim = (concept_norm * concept_aug_norm).sum(dim=-1).mean()
            contrastive_loss = 1.0 - pos_sim
            loss_dict["contrastive_loss"] = contrastive_loss
            total_loss = total_loss + contrastive_loss

        # 2. 跨模态对齐损失：视觉概念与文本嵌入对齐
        if text_embedding is not None:
            text_norm = F.normalize(text_embedding, dim=-1)
            concept_norm = F.normalize(concept, dim=-1)
            alignment_loss = 1.0 - (concept_norm * text_norm).sum(dim=-1).mean()
            loss_dict["alignment_loss"] = alignment_loss
            total_loss = total_loss + alignment_loss

        # 3. 概念正则化（防止坍缩）
        concept_std = concept.std(dim=0).mean()
        reg_loss = F.relu(0.1 - concept_std)  # 鼓励多样性
        loss_dict["reg_loss"] = reg_loss
        total_loss = total_loss + 0.01 * reg_loss

        loss_dict["total_loss"] = total_loss
        return loss_dict

    def get_understanding_params(self) -> list:
        """获取理解头可训练参数"""
        if not getattr(self, "_understanding_enabled", False):
            return []
        return list(self.concept_head.parameters()) + list(self.scene_head.parameters())
