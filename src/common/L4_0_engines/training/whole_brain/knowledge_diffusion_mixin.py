# -*- coding: utf-8 -*-
"""
知识扩散 Mixin — 给全脑训练引擎加知识扩散能力

功能：
    把语言区域的预训练知识，通过对齐损失扩散到全脑其他脑区

使用方式：
    在 WholeBrainTrainingEngine 类的继承列表里加上 KnowledgeDiffusionMixin
    然后配置启用即可

创建时间：2026-09-17
关联事故：P310 第三方权重对齐与语言模型树缺失事故
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Dict, Any

from common.L4_0_engines.training.knowledge_diffusion_engine import (
    KnowledgeDiffusionEngine,
)


class KnowledgeDiffusionMixin:
    """
    知识扩散 Mixin

    给训练引擎增加：
        1. 知识扩散引擎实例
        2. 配置加载（从unified_training.yaml读配置）
        3. 训练时自动计算扩散损失
    """

    def _init_knowledge_diffusion(self):
        """初始化知识扩散引擎（在主__init__最后调用）"""
        self._knowledge_diffusion_engine: Optional[KnowledgeDiffusionEngine] = None
        self._knowledge_diffusion_weight: float = 0.0  # 0=关闭
        self._knowledge_diffusion_lang_dim: int = 896
        self._knowledge_diffusion_brain_dims: Dict[str, int] = {}

    def _load_knowledge_diffusion_config(self, cfg: Dict[str, Any]):
        """
        从配置加载知识扩散设置

        配置位置：unified_training.yaml → knowledge_diffusion
        """
        kd_cfg = cfg.get("knowledge_diffusion", {})
        if not kd_cfg:
            return

        # 权重（0=关闭）
        self._knowledge_diffusion_weight = float(
            kd_cfg.get("weight", 0.0)
        )

        if self._knowledge_diffusion_weight <= 0:
            return  # 关闭状态，不创建引擎

        # 语言维度
        self._knowledge_diffusion_lang_dim = int(
            kd_cfg.get("language_dim", 896)
        )

        # 脑区维度映射
        self._knowledge_diffusion_brain_dims = dict(
            kd_cfg.get("brain_dims", {})
        )

        # 创建知识扩散引擎
        if self._knowledge_diffusion_brain_dims:
            self._knowledge_diffusion_engine = KnowledgeDiffusionEngine(
                language_dim=self._knowledge_diffusion_lang_dim,
                brain_dims=self._knowledge_diffusion_brain_dims,
                alignment_loss_weight=self._knowledge_diffusion_weight,
            )
            print(
                f"[P310] 知识扩散引擎已启用，权重={self._knowledge_diffusion_weight}，"
                f"脑区={list(self._knowledge_diffusion_brain_dims.keys())}"
            )

    def _compute_knowledge_diffusion_loss(
        self,
        language_repr: torch.Tensor,
        brain_reprs: Dict[str, torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """
        计算知识扩散对齐损失

        参数：
            language_repr: 语言区域的表示 [batch, seq_len, lang_dim]
            brain_reprs: 其他脑区的表示 {brain_name: tensor}

        返回：扩散损失（如果启用），否则None
        """
        if self._knowledge_diffusion_engine is None:
            return None

        if language_repr is None or not brain_reprs:
            return None

        try:
            loss = self._knowledge_diffusion_engine.compute_alignment_loss(
                language_representation=language_repr,
                brain_representations=brain_reprs,
            )
            return loss
        except Exception as e:
            # 出错了就静默跳过，不影响主训练
            return None

    def get_knowledge_diffusion_stats(self) -> Dict[str, Any]:
        """获取知识扩散统计信息"""
        return {
            "enabled": self._knowledge_diffusion_engine is not None,
            "weight": self._knowledge_diffusion_weight,
            "diffused_brains": list(self._knowledge_diffusion_brain_dims.keys())
            if self._knowledge_diffusion_brain_dims
            else [],
        }
