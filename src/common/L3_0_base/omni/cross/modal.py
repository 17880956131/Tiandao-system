# -*- coding: utf-8 -*-
"""
全模态跨模态融合 — OmniCrossModalFusion

核心思想：
  替代 198 个独立 bridge/fuse/align/cross 文件。
  一个 Transformer 处理所有模态对的融合，O(n²) → O(1)。

  Wan-Streamer 风格：所有模态 token → 同一个 Transformer → 统一输出

用法:
  from common.L3_0_base import OmniCrossModalFusion, OmniTokenBatch

  fusion = OmniCrossModalFusion(dim=512, num_layers=4)
  output = fusion(token_batch)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule
from common.L3_0_base.omni.config import OmniTokenBatch, ModalType

logger = logging.getLogger("OmniCrossModalFusion")


class OmniCrossModalFusion(BaseModule):
    """全模态跨模态融合

    替代 198 个独立 bridge 文件。
    所有模态的 token 拼接后通过 1 个 Transformer，用模态类型嵌入区分来源。

    三种融合模式:
      transformer — 标准多头注意力融合（最通用）
      linear     — 拼接+线性投影（最快，适合实时）
      moe        — 混合专家融合（最大容量，适合复杂场景）
    """

    def __init__(
        self,
        dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        mode: str = "transformer",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.mode = mode
        self.dropout = dropout

        self._fusion = None
        self._modal_embeddings = None
        self._output_proj = None
        self._built = False

    def build(self) -> None:
        if self._built:
            return
        try:
            import torch.nn as nn

            self._modal_embeddings = nn.Embedding(20, self.dim)

            if self.mode == "transformer":
                layer = nn.TransformerEncoderLayer(
                    d_model=self.dim,
                    nhead=self.num_heads,
                    dropout=self.dropout,
                    batch_first=True,
                )
                self._fusion = nn.TransformerEncoder(layer, num_layers=self.num_layers)
            elif self.mode == "linear":
                self._fusion = nn.Sequential(
                    nn.Linear(self.dim, self.dim * 2),
                    nn.ReLU(),
                    nn.Linear(self.dim * 2, self.dim),
                )
            elif self.mode == "moe":
                self._fusion = nn.ModuleList([
                    nn.Sequential(
                        nn.Linear(self.dim, self.dim * 2),
                        nn.ReLU(),
                        nn.Linear(self.dim * 2, self.dim),
                    )
                    for _ in range(4)
                ])
            else:
                layer = nn.TransformerEncoderLayer(
                    d_model=self.dim, nhead=self.num_heads,
                    dropout=self.dropout, batch_first=True,
                )
                self._fusion = nn.TransformerEncoder(layer, num_layers=self.num_layers)

            self._output_proj = nn.Linear(self.dim, self.dim)
            self._built = True

            logger.info(
                "OmniCrossModalFusion built: mode=%s dim=%d layers=%d heads=%d",
                self.mode, self.dim, self.num_layers, self.num_heads,
            )
        except ImportError:
            logger.warning("torch not available")

    def forward(self, token_batch: OmniTokenBatch) -> Any:
        if not self._built:
            self.build()

        tokens = token_batch.tokens
        if not tokens:
            return None

        try:
            import torch

            seqs = []
            for i, (modal_name, modal_tokens) in enumerate(tokens.items()):
                if modal_tokens is None:
                    continue
                if modal_tokens.dim() == 2:
                    modal_tokens = modal_tokens.unsqueeze(0)
                modal_tokens = self._pad_to_dim(modal_tokens)

                modal_id = self._modal_id(modal_name)
                modal_emb = self._modal_embeddings(
                    torch.tensor([modal_id], device=modal_tokens.device)
                )
                modal_tokens = modal_tokens + modal_emb.unsqueeze(0)
                seqs.append(modal_tokens)

            if not seqs:
                return None

            if len(seqs) == 1:
                fused = self._output_proj(seqs[0].mean(dim=1))
                return fused

            max_dim = max(s.shape[-1] for s in seqs)
            padded = [self._pad_to_dim(s, max_dim) for s in seqs]
            combined = torch.cat(padded, dim=1)

            if self.mode == "transformer":
                fused = self._fusion(combined)
            elif self.mode == "moe":
                outputs = [expert(combined) for expert in self._fusion]
                gates = torch.softmax(
                    torch.randn(len(outputs), device=combined.device), dim=0
                )
                fused = sum(g * o for g, o in zip(gates, outputs))
            else:
                fused = self._fusion(combined)

            output = self._output_proj(fused.mean(dim=1))
            return output

        except ImportError:
            return token_batch

    def _modal_id(self, modal_name: str) -> int:
        _ids = {
            "vision": 0, "audio": 1, "text": 2,
            "haptic": 3, "thermal": 4,
            "proprioception": 5, "interoception": 6,
            "olfactory": 7, "gustatory": 8,
            "em_field": 9, "radar_lidar": 10,
            "temporal": 11, "emotion": 12,
            "social_context": 13, "symbolic": 14,
            "meta_self": 15, "fusion": 16,
        }
        return _ids.get(modal_name, 17)

    def _pad_to_dim(self, x: Any, target_dim: Optional[int] = None) -> Any:
        if target_dim is None:
            target_dim = self.dim
        try:
            import torch
            current_dim = x.shape[-1]
            if current_dim < target_dim:
                pad = torch.zeros(
                    *x.shape[:-1], target_dim - current_dim,
                    device=x.device, dtype=x.dtype,
                )
                return torch.cat([x, pad], dim=-1)
            return x
        except ImportError:
            return x

    def fuse_modalities(self, **modal_tensors: Any) -> Any:
        batch = OmniTokenBatch(tokens=modal_tensors)
        return self(batch)
