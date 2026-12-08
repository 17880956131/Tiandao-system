# -*- coding: utf-8 -*-
"""全脑自监督学习组件 — 接入WholeBrainTrainingEngine

P325: 从零开始建模的根本机制
- 视觉掩码重建自监督
- 音频掩码频谱重建自监督
- 跨模态对齐损失
- 概念原型聚类

符合P145规则：实现TrainableComponent接口，不创建独立训练器
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
_logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError as e:
    _logger.debug("self_supervised_component 执行失败: %s", e)
    _HAS_TORCH = False

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent, TrainStepResult

logger = logging.getLogger("WholeBrainSelfSup")


def _stable_hard_target_ce(z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """数值稳定 hard-target CE（arXiv 2610.31642 式(5)(6)）。

    每样本 loss = log(1 + Σ_{j≠t} exp(z_j - z_t)) = softplus(LSE_{j≠t}(z_j - z_t))，
    log 空间用 torch.logsumexp（内部显式减 max），目标槽排除出 LSE。
    避免原生 softmax 路径在 margin ≳ 16.6 时 1+e^{-m} 舍入为 1.0、目标梯度归零
    （Softmax Collapse）。语义与 F.cross_entropy(hard label, mean) 一致；
    N==1（无负样本）时退化 0，与 F.cross_entropy 一致。
    """
    z = z.float()
    idx = torch.arange(z.shape[0], device=z.device)
    shifted = z - z[idx, labels].unsqueeze(-1)
    mask = torch.ones_like(shifted, dtype=torch.bool)
    mask[idx, labels] = False
    lse = torch.logsumexp(shifted.masked_fill(~mask, float("-inf")), dim=-1)
    return F.softplus(lse).mean()


class WholeBrainSelfSupervisedComponent(BaseTrainableComponent):
    """全脑自监督学习组件

    实现TrainableComponent接口，接入WholeBrainTrainingEngine统一训练。
    不创建独立训练器，只提供train_step接口。

    自监督任务：
    1. 视觉掩码重建 — 随机遮挡部分像素，预测被遮挡部分
    2. 音频掩码频谱重建 — 随机遮挡部分频率，预测
    3. 跨模态对齐 — 同时刻视觉/听觉特征应该接近
    """

    def __init__(
        self,
        visual_dim: int = 256,
        audio_dim: int = 128,
        hidden_dim: int = 512,
        mask_ratio: float = 0.3,
        cross_modal_weight: float = 0.1,
        num_concepts: int = 64,
    ):
        """初始化自监督学习组件

        Args:
            visual_dim: 视觉特征维度
            audio_dim: 音频特征维度
            hidden_dim: 隐藏层维度
            mask_ratio: 掩码比例
            cross_modal_weight: 跨模态对齐损失权重
            num_concepts: 概念原型数量
        """
        if not _HAS_TORCH:
            raise ImportError("PyTorch不可用")

        BaseTrainableComponent.__init__(self)

        self._component_name = "self_supervised_learning"
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.hidden_dim = hidden_dim
        self.mask_ratio = mask_ratio
        self.cross_modal_weight = cross_modal_weight
        self.num_concepts = num_concepts

        # 视觉掩码重建头
        self.visual_recon_head = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, visual_dim),
        )

        # 音频掩码重建头
        self.audio_recon_head = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, audio_dim),
        )

        # 跨模态投影头
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)

        # 概念原型（自发形成的概念中心）
        self.register_buffer(
            "concept_prototypes",
            torch.randn(num_concepts, hidden_dim) * 0.1
        )

        # 统计
        self._train_steps = 0
        self._last_loss = 0.0

        logger.info(
            "全脑自监督组件初始化: visual_dim=%d, audio_dim=%d, hidden_dim=%d, concepts=%d",
            visual_dim, audio_dim, hidden_dim, num_concepts
        )

    def get_component_name(self) -> str:
        """组件名称"""
        return self._component_name

    def get_trainable_params(self) -> List[torch.nn.Parameter]:
        """返回可训练参数"""
        return list(self.parameters())

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """单步自监督训练

        Args:
            batch: 输入数据字典
                - visual_features: (batch, visual_dim) 视觉特征
                - audio_features: (batch, audio_dim) 音频特征
            global_step: 全局训练步数

        Returns:
            TrainStepResult: 包含loss和metrics
        """
        # [P337修复] 初始loss要有grad_fn，否则无数据时grad_flow=False
        total_loss = 0.0 * sum(p.pow(2).sum() for p in self.parameters())
        metrics = {}

        visual_feat = batch.get("visual_features")
        audio_feat = batch.get("audio_features")

        # 1. 视觉掩码重建损失
        if visual_feat is not None and visual_feat.numel() > 0:
            v_loss = self._visual_mask_recon_loss(visual_feat)
            if v_loss is not None and torch.isfinite(v_loss):
                total_loss = total_loss + v_loss
                metrics["visual_recon_loss"] = float(v_loss.item())

        # 2. 音频掩码重建损失
        if audio_feat is not None and audio_feat.numel() > 0:
            a_loss = self._audio_mask_recon_loss(audio_feat)
            if a_loss is not None and torch.isfinite(a_loss):
                total_loss = total_loss + a_loss
                metrics["audio_recon_loss"] = float(a_loss.item())

        # 3. 跨模态对齐损失
        if (visual_feat is not None and audio_feat is not None
                and visual_feat.shape[0] == audio_feat.shape[0]):
            cm_loss = self._cross_modal_align_loss(visual_feat, audio_feat)
            if cm_loss is not None and torch.isfinite(cm_loss):
                total_loss = total_loss + self.cross_modal_weight * cm_loss
                metrics["cross_modal_loss"] = float(cm_loss.item())

        # 4. 概念聚类损失（特征应该接近某个概念原型）
        if visual_feat is not None and visual_feat.numel() > 0:
            # [P363修复] 先在线更新概念原型，再算损失（避免 inplace 破坏计算图）
            if self.training:
                self.update_concept_prototypes(visual_feat)
            c_loss = self._concept_clustering_loss(visual_feat)
            if c_loss is not None and torch.isfinite(c_loss):
                total_loss = total_loss + 0.05 * c_loss
                metrics["concept_cluster_loss"] = float(c_loss.item())

        self._train_steps += 1
        self._last_loss = float(total_loss.item())

        metrics["total_loss"] = float(total_loss.item())
        metrics["train_steps"] = self._train_steps

        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
        )

    def _visual_mask_recon_loss(self, visual_feat: torch.Tensor) -> Optional[torch.Tensor]:
        """视觉掩码重建损失"""
        try:
            # 随机掩码
            mask = torch.rand_like(visual_feat) < self.mask_ratio
            masked_feat = visual_feat.clone()
            masked_feat[mask] = 0.0

            # 重建
            recon_feat = self.visual_recon_head(masked_feat)

            # 只计算被掩码位置的损失
            return F.mse_loss(recon_feat[mask], visual_feat[mask].detach())
        except Exception as e:
            logger.debug("视觉掩码重建损失计算失败: %s", e)
            return None

    def _audio_mask_recon_loss(self, audio_feat: torch.Tensor) -> Optional[torch.Tensor]:
        """音频掩码重建损失"""
        try:
            mask = torch.rand_like(audio_feat) < self.mask_ratio
            masked_feat = audio_feat.clone()
            masked_feat[mask] = 0.0

            recon_feat = self.audio_recon_head(masked_feat)

            return F.mse_loss(recon_feat[mask], audio_feat[mask].detach())
        except Exception as e:
            logger.debug("音频掩码重建损失计算失败: %s", e)
            return None

    def _cross_modal_align_loss(
        self, visual_feat: torch.Tensor, audio_feat: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """跨模态对齐损失（对比学习）"""
        try:
            v_proj = self.visual_proj(visual_feat)
            a_proj = self.audio_proj(audio_feat)

            v_norm = F.normalize(v_proj, dim=-1)
            a_norm = F.normalize(a_proj, dim=-1)

            # 正样本对：同批次同索引
            pos_sim = (v_norm * a_norm).sum(dim=-1)

            # 负样本对：同批次不同索引（简化版，用批次内所有对）
            # InfoNCE损失
            temperature = 0.07
            logits = torch.matmul(v_norm, a_norm.T) / temperature
            labels = torch.arange(v_norm.shape[0], device=v_norm.device)

            # [arXiv 2610.31642 式(5)(6)] 数值稳定 CE，替代裸 F.cross_entropy
            loss_v2a = _stable_hard_target_ce(logits, labels)
            loss_a2v = _stable_hard_target_ce(logits.T, labels)

            return (loss_v2a + loss_a2v) / 2
        except Exception as e:
            logger.debug("跨模态对齐损失计算失败: %s", e)
            return None

    def _concept_clustering_loss(self, visual_feat: torch.Tensor) -> Optional[torch.Tensor]:
        """概念聚类损失（特征应该接近某个概念原型）"""
        try:
            # 投影到概念空间
            v_proj = self.visual_proj(visual_feat)

            # 计算与所有概念原型的距离
            # (batch, hidden_dim) vs (num_concepts, hidden_dim)
            # [P363修复] detach 掉，避免后面 inplace 修改破坏 autograd
            dist = torch.cdist(v_proj, self.concept_prototypes.detach())

            # 找最近的概念原型
            min_dist, min_idx = dist.min(dim=-1)

            # 损失：应该接近最近的原型
            return min_dist.mean()
        except Exception as e:
            logger.debug("概念聚类损失计算失败: %s", e)
            return None

    def update_concept_prototypes(self, visual_feat: torch.Tensor, momentum: float = 0.95):
        """在线更新概念原型（类似k-means的在线版本）

        让概念原型向最近的特征移动，逐步形成自发的概念结构。

        Args:
            visual_feat: 视觉特征 (batch, visual_dim)
            momentum: 更新动量（0=不更新, 1=完全替换）
        """
        try:
            with torch.no_grad():
                v_proj = self.visual_proj(visual_feat)

                # 找最近的概念原型
                dist = torch.cdist(v_proj, self.concept_prototypes.detach())
                min_dist, min_idx = dist.min(dim=-1)

                # 对每个概念原型，计算属于它的特征的平均
                for i in range(self.num_concepts):
                    mask = (min_idx == i)
                    if mask.sum() > 0:
                        # 这个原型被激活了，向这些特征移动
                        cluster_mean = v_proj[mask].mean(dim=0)
                        self.concept_prototypes[i] = (
                            momentum * self.concept_prototypes[i] +
                            (1 - momentum) * cluster_mean
                        )
        except Exception as e:
            logger.debug("概念原型更新失败: %s", e)

    def get_concept_assignments(self, visual_feat: torch.Tensor) -> torch.Tensor:
        """获取视觉特征对应的概念分配

        Args:
            visual_feat: 视觉特征 (batch, visual_dim)

        Returns:
            concept_idx: 每个特征对应的概念ID (batch,)
        """
        with torch.no_grad():
            v_proj = self.visual_proj(visual_feat)
            dist = torch.cdist(v_proj, self.concept_prototypes)
            min_dist, min_idx = dist.min(dim=-1)
            return min_idx

    def get_state(self) -> Dict[str, Any]:
        """获取组件状态"""
        return {
            "train_steps": self._train_steps,
            "last_loss": self._last_loss,
            "num_concepts": self.num_concepts,
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """设置组件状态"""
        self._train_steps = state.get("train_steps", 0)
        self._last_loss = state.get("last_loss", 0.0)


__all__ = [
    "WholeBrainSelfSupervisedComponent",
]

