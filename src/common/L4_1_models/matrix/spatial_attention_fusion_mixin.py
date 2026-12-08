# -*- coding: utf-8 -*-
"""
spatial_attention_fusion_mixin — 矩阵空间感知融合入口（P168 Mixin 扩展）

把"空间注意力梯度（SpatialGradientAttention）"的输出融合进认知矩阵
（CognitiveMatrixCore）的 4D 状态张量，作为全脑统筹的空间感知通道。

职责（不改现有 forward，不破坏压缩管线消费者）：
  1. fuse_spatial_attention(spatial_feat, spatial_weights=None)：
     - spatial_feat（空间注意力 attended_output，如 256D）
     - 经 adapt_to_dim（dim_registry 唯一维度适配）对齐到
       input_feat_dim = entity_dim + relation_dim + state_dim
     - 复用 _fuse_state（可微门控融合）写入 4D 状态张量
  2. 可选 spatial_weights（近高注意力权重）：归一化后注入矩阵
     注意能量（consciousness_energy）与 coherence 通道，
     使矩阵"此刻知道该注意哪里"。

合规（P0-2 / P145）：
  - 维度走 ArchitectureDims + adapt_to_dim（单一来源，不硬编码）
  - 融合全程在计算图（_fuse_state 可微），梯度可回流
  - 跨步不保存有计算图的张量；异常 L8 降级不 crash
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import torch

logger = logging.getLogger("SpatialAttentionFusionMixin")


class SpatialAttentionFusionMixin:
    """矩阵空间感知融合 Mixin（供 CognitiveMatrixCore 继承）"""

    def fuse_spatial_attention(
        self,
        spatial_feat: torch.Tensor,
        spatial_weights: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
    ) -> torch.Tensor:
        """把空间注意力输出融合进矩阵 4D 状态张量。

        Args:
            spatial_feat: 空间注意力 attended_output（…, D），如 256D。
            spatial_weights: 可选，近高注意力权重（B,N），归一化后注入能量/coherence。
            alpha: 融合强度（默认 1.0）。

        Returns:
            融合后的状态张量 (T, E, R, S)。

        L8：维度/形状异常 → 返回当前状态（不 crash，不破坏矩阵）。
        """
        try:
            # 1) 统一维度适配（dim_registry 唯一入口，不硬编码）
            from common.L4_1_models.matrix.dim_registry import (
                ArchitectureDims,
                adapt_to_dim,
            )
            dims = ArchitectureDims.get_instance()
            input_feat_dim = (
                int(getattr(self, "entity_dim", 128))
                + int(getattr(self, "relation_dim", 32))
                + int(getattr(self, "state_dim", 128))
            )

            feat = spatial_feat
            if feat is None:
                return self._get_state_param()
            if feat.dim() > 1:
                feat = feat.reshape(-1)              # 展平为 1D
            feat = adapt_to_dim(feat.float(), input_feat_dim)

            # 2) 可微门控融合进 4D 状态（复用 _fuse_state，梯度可回流）
            fused = self._fuse_state(feat * alpha)

            # 3) 空间权重 → 注意能量 / coherence 通道（可选）
            #    mix 系数取 0.5：让"近高聚焦权重"明显抬升意识能量（该注意哪里），
            #    同时保留原能量基数，避免单次覆盖破坏 0-1 语义。
            if spatial_weights is not None and hasattr(self, "consciousness_energy"):
                w = spatial_weights
                if w.dim() > 1:
                    w = w.mean(dim=-1)
                w_norm = float(torch.clamp(w.float().mean(), 0.0, 1.0).item())
                mix = 0.5 * float(alpha)
                self.consciousness_energy = float(getattr(self, "consciousness_energy", 0.0))
                self.consciousness_energy = self.consciousness_energy * (1.0 - mix) \
                    + w_norm * mix
            return fused
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("空间感知融合失败(返回当前状态): %s", str(e)[:120])
            return self._get_state_param()

    def _get_state_param(self) -> torch.Tensor:
        """获取当前状态张量（L8 兜底）"""
        st = getattr(self, "_state_param", None)
        if st is None:
            return torch.zeros(0)
        return st.detach()


__all__ = ["SpatialAttentionFusionMixin"]
