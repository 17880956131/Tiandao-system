#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图神经网络融合层 - 利用图谱结构融合多模态信息

[2026-08-27 样板改造] numpy 版 → nn.Module 可训练版：
  - 权重 Parameter 化（gnn_weights/gnn_biases/attention_weights 可被优化器接管、自动求导）
  - 类改继承 nn.Module 并调用 super().__init__()
  - 新增 forward(x, adjacency) 统一训练图接口（可被 BrainTrainChain try_forward 探测驱动）
  - schema 对齐当前 MultimodalConceptNode（embedding/meta/modality/confidence，替代旧
    embeddings/modality_features/properties/concept_text）
"""

import torch
import torch.nn as nn
import logging
from typing import List, Dict, Any, Optional

from common.L1_0_definitions.types.multimodal_types import MultimodalConceptNode


class GraphFusionLayer(nn.Module):
    """图神经网络融合层（nn.Module 可训练版）"""

    def __init__(self, embedding_dim: int = 512, num_layers: int = 2):
        """
        初始化图融合层

        Args:
          embedding_dim: 嵌入维度
          num_layers: GNN层数
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers

        # 输入投影：把任意维度输入映射到 embedding_dim（兼作训练链维度推断信号）
        self.input_projection = nn.Linear(embedding_dim, embedding_dim)

        # GNN参数（Parameter化 → 可自动求导 / 优化器托管）
        self.gnn_weights = nn.ParameterList([
            nn.Parameter(torch.randn(embedding_dim, embedding_dim) * 0.01)
            for _ in range(num_layers)
        ])

        self.gnn_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(embedding_dim))
            for _ in range(num_layers)
        ])

        # 注意力权重
        self.attention_weights = nn.Parameter(torch.randn(embedding_dim, 1) * 0.01)

        logging.info(f"图融合层初始化完成,GNN层数: {num_layers}")

    def forward(self, x: torch.Tensor,
                adjacency: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向传播（统一训练图接口）

        x: (num_nodes, embedding_dim) 或 (batch, num_nodes, embedding_dim) 特征张量
        adjacency: (num_nodes, num_nodes) 邻接矩阵；None 时用自环恒等矩阵
        返回融合后的特征张量，形态与 x 一致
        """
        if not torch.is_tensor(x):
            x = torch.as_tensor(x, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)

        x = self._resize_features(x, self.embedding_dim)
        x = self.input_projection(x)

        if x.dim() == 2:
            return self._attention_weighted(x, adjacency)

        return torch.stack([self._attention_weighted(xi, adjacency) for xi in x])

    def _attention_weighted(self, x: torch.Tensor,
                            adjacency: Optional[torch.Tensor]) -> torch.Tensor:
        """GNN 消息传递 + 融合注意力加权（使 attention_weights 参与训练）"""
        out = self._gnn_pass(x, adjacency)
        att = self._node_attention(out)
        return out * att.unsqueeze(-1)

    def _node_attention(self, x: torch.Tensor) -> torch.Tensor:
        """计算节点融合注意力权重（softmax 归一）"""
        if x.dim() > 2:
            x = x.mean(dim=0)
        if x.size(-1) != self.embedding_dim:
            x = self._resize_features(x, self.embedding_dim)

        attention_scores = x @ self.attention_weights  # (num_nodes, 1)
        attention_scores = attention_scores.squeeze(-1)
        if attention_scores.numel() == 0:
            return attention_scores

        exp_scores = torch.exp(attention_scores - attention_scores.max())
        return exp_scores / exp_scores.sum()

    def _gnn_pass(self, x: torch.Tensor,
                  adjacency: Optional[torch.Tensor]) -> torch.Tensor:
        """对单层邻接张量 (num_nodes, embedding_dim) 执行 GNN 消息传递"""
        num_nodes = x.size(0)

        if adjacency is None:
            adjacency = torch.eye(num_nodes, device=x.device, dtype=x.dtype)
        else:
            adjacency = adjacency.float().to(x.device)

        if adjacency.dim() != 2 or adjacency.size(0) != num_nodes:
            adjacency = torch.eye(num_nodes, device=x.device, dtype=x.dtype)

        for layer_idx in range(self.num_layers):
            degree = adjacency.sum(dim=1, keepdim=True)
            degree_inv = torch.diag(
                1.0 / torch.sqrt(torch.clamp(degree.flatten(), min=1e-6)))
            adjacency_normalized = degree_inv @ adjacency @ degree_inv

            x = torch.tanh(
                adjacency_normalized @ x @ self.gnn_weights[layer_idx]
                + self.gnn_biases[layer_idx])

        return x

    def _resize_features(self, x: torch.Tensor, target_dim: int) -> torch.Tensor:
        """调整特征维度（不足补零，超出截断）"""
        current_dim = x.size(-1)
        if current_dim == target_dim:
            return x
        if current_dim > target_dim:
            return x[..., :target_dim]
        padded = torch.zeros(
            *x.shape[:-1], target_dim,
            device=x.device, dtype=x.dtype
        )
        padded[..., :current_dim] = x
        return padded

    def build_adjacency(self, nodes: List[MultimodalConceptNode],
                        edges: List[Dict[str, Any]],
                        device: Optional[torch.device] = None) -> torch.Tensor:
        """构建邻接矩阵（返回 2D torch.Tensor）"""
        num_nodes = len(nodes)
        adjacency = torch.eye(num_nodes)

        node_id_to_idx = {node.concept_id: i for i, node in enumerate(nodes)}

        for edge in edges:
            src = edge.get('source')
            tgt = edge.get('target')
            if src in node_id_to_idx and tgt in node_id_to_idx:
                i = node_id_to_idx[src]
                j = node_id_to_idx[tgt]
                weight = edge.get('properties', {}).get('weight', 1.0)
                adjacency[i, j] = weight
                adjacency[j, i] = weight

        return adjacency.to(device) if device is not None else adjacency

    def aggregate_features(self, nodes: List[MultimodalConceptNode],
                           adjacency: Optional[torch.Tensor] = None
                           ) -> List[MultimodalConceptNode]:
        """使用GNN聚合特征（图语义路径，schema 对齐当前 MultimodalConceptNode）"""
        num_nodes = len(nodes)
        if num_nodes == 0:
            return nodes

        X = torch.stack([self._node_feature(node) for node in nodes])
        if adjacency is None:
            adjacency = torch.eye(num_nodes)
        X = self._gnn_pass(X, adjacency)

        updated_nodes = []
        for i, node in enumerate(nodes):
            updated_nodes.append(MultimodalConceptNode(
                concept_id=node.concept_id,
                concept_name=node.concept_name,
                modality=node.modality,
                embedding=X[i].detach().cpu().numpy(),
                meta=dict(node.meta),
                confidence=node.confidence,
            ))
        return updated_nodes

    def compute_fusion_attention(self, x: torch.Tensor) -> torch.Tensor:
        """计算融合注意力权重（基于特征张量）"""
        if not torch.is_tensor(x):
            x = torch.as_tensor(x, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() == 3:
            x = x.mean(dim=0)
        if x.size(-1) != self.embedding_dim:
            x = self._resize_features(x, self.embedding_dim)

        attention_scores = x @ self.attention_weights  # (num_nodes, 1)
        attention_scores = attention_scores.squeeze(-1)
        if attention_scores.numel() == 0:
            return attention_scores

        exp_scores = torch.exp(attention_scores - attention_scores.max())
        attention = exp_scores / exp_scores.sum()
        return attention

    def _node_feature(self, node: MultimodalConceptNode) -> torch.Tensor:
        """从节点提取固定 embedding_dim 特征向量"""
        if node.embedding is not None:
            emb = node.embedding
            feat = emb.float() if torch.is_tensor(emb) \
                else torch.as_tensor(emb, dtype=torch.float32)
            return self._resize_features(feat, self.embedding_dim)

        vals = [v for v in node.meta.values() if isinstance(v, (int, float))]
        feat = torch.zeros(self.embedding_dim, dtype=torch.float32)
        if vals:
            base = torch.as_tensor(vals, dtype=torch.float32)
            n = min(base.size(0), self.embedding_dim)
            feat[:n] = base[:n]
        return feat
