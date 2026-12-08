# -*- coding: utf-8 -*-
"""[P1052-批2] 图引擎自监督重构 — 共享单例 backbone + 注入式 head + 装配器。

口径（对齐 dream_reconstruction 范式）：
  - GraphSignalBackbone 是可被多头部复用的共享信号底层，装配器只创建一次、注入引用；
    它把真实语音韵律特征 (B,3,T) 确定性池化+投影为节点特征 (B,embedding_dim)；
  - GraphEngine（节点嵌入投影）作为共享底层由装配器建一次、注入，禁止各自 new；
  - GraphReconstructionHead 构造强制注入 backbone + graph_engine（非 None，否则 TypeError）；
  - head 只做前向 + 自监督重构损失（节点投影后解码回真实特征，MSE），不创建优化器、
    不 backward；目标即真实特征的时间均值，无 randn/无标签/无模拟。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L4_1_models.cognitive.engine.graph import GraphEngine  # noqa: E402


class GraphSignalBackbone(nn.Module):
    """共享信号底层（单例子模块）：真实特征 (B,3,T) -> 节点特征 (B,embedding_dim)。"""

    def __init__(self, embedding_dim: int = 32) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.encoder = nn.Sequential(
            nn.Linear(3, embedding_dim),
            nn.Tanh(),
        )

    def forward(self, real_features: torch.Tensor) -> torch.Tensor:
        pooled = real_features.mean(dim=2)          # (B,3)
        return self.encoder(pooled)                 # (B,embedding_dim)


class GraphReconstructionHead(nn.Module):
    """图重构头：注入共享 backbone + graph_engine，输出自监督重构损失。"""

    def __init__(self,
                 backbone: GraphSignalBackbone,
                 graph_engine: GraphEngine) -> None:
        super().__init__()
        if not isinstance(backbone, GraphSignalBackbone):
            raise TypeError(
                "GraphReconstructionHead 需要注入 GraphSignalBackbone 实例，"
                "禁止自行 new 或传 None"
            )
        if not isinstance(graph_engine, GraphEngine):
            raise TypeError(
                "GraphReconstructionHead 需要注入 GraphEngine 实例，"
                "禁止自行 new 或传 None"
            )
        self.backbone = backbone
        self.graph_engine = graph_engine
        emb = backbone.embedding_dim
        self.decoder = nn.Linear(emb, 3)

    def forward(self, real_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        node = self.backbone(real_features)              # (B,emb)
        projected = self.graph_engine(node)              # (B,emb)
        recon = self.decoder(projected)                  # (B,3)
        target = real_features.mean(dim=2)               # (B,3) 真实目标
        loss = F.mse_loss(recon, target)
        return {
            "loss": loss,
            "recon": recon,
            "node_norm": projected.norm(dim=-1).mean(),
        }

    def loss_step(self, real_features: torch.Tensor
                  ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward(real_features)
        loss = out["loss"]
        return loss, {
            "loss": float(loss.item()),
            "node_norm": float(out["node_norm"].item()),
        }


def assemble_graph_reconstruction(embedding_dim: int = 32):
    """唯一装配入口：backbone 与 graph_engine 各创建一次，注入 head。"""
    backbone = GraphSignalBackbone(embedding_dim=embedding_dim)
    graph_engine = GraphEngine(name="graph_reconstruction_p1052",
                               embedding_dim=embedding_dim)
    head = GraphReconstructionHead(backbone, graph_engine)
    return head, backbone, graph_engine


def build_head_with_backbone(backbone: GraphSignalBackbone,
                             graph_engine: GraphEngine
                             ) -> GraphReconstructionHead:
    """复用同一 backbone + graph_engine 再装配一个 head（验证单例共享）。"""
    return GraphReconstructionHead(backbone, graph_engine)
