# -*- coding: utf-8 -*-
"""
增强融合思维导图模块 - Enhanced Fusion Mind Map
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

from common.L1_0_definitions.types.multimodal.mind_map_types import MindNode


class MindMapEnhancedFusion(nn.Module):
    """增强融合思维导图"""

    def __init__(self, max_nodes: int = 1000, embedding_dim: int = 256):
        super().__init__()
        self.max_nodes = max_nodes
        self.embedding_dim = embedding_dim

        self.node_embeddings = nn.Parameter(
            torch.randn(max_nodes, embedding_dim)
        )

        self.edge_weights = nn.Parameter(
            torch.randn(max_nodes, max_nodes) * 0.01
        )

        self.node_types = {}
        self.node_registry = {}
        self.next_node_id = 0

        self.fusion_layer = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def _determine_node_type(self, name: str) -> str:
        """确定节点类型"""
        name_lower = name.lower()

        if any(kw in name_lower for kw in ['concept', '概念']):
            return 'concept'
        elif any(kw in name_lower for kw in ['entity', '实体']):
            return 'entity'
        elif any(kw in name_lower for kw in ['relation', '关系']):
            return 'relation'
        elif any(kw in name_lower for kw in ['attribute', '属性']):
            return 'attribute'
        else:
            return 'concept'

    def add_node(self, name: str, node_type: Optional[str] = None,
                 embedding: Optional[torch.Tensor] = None) -> int:
        """添加思维节点"""
        if self.next_node_id >= self.max_nodes:
            raise ValueError("已达到最大节点数")

        if name in self.node_registry:
            return self.node_registry[name]

        if node_type is None:
            node_type = self._determine_node_type(name)

        self.node_registry[name] = self.next_node_id
        self.node_types[self.next_node_id] = node_type

        if embedding is not None:
            with torch.no_grad():
                self.node_embeddings[self.next_node_id] = embedding

        node_id = self.next_node_id
        self.next_node_id += 1
        return node_id

    def add_edge(self, source: str, target: str,
                 weight: float = 1.0, bidirectional: bool = True):
        """添加思维连接边"""
        if source not in self.node_registry:
            self.add_node(source)
        if target not in self.node_registry:
            self.add_node(target)

        src_id = self.node_registry[source]
        tgt_id = self.node_registry[target]

        with torch.no_grad():
            self.edge_weights[src_id, tgt_id] = weight
            if bidirectional:
                self.edge_weights[tgt_id, src_id] = weight

    def forward(self, input_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播:融合思维导图与输入特征"""
        # [P694 维度契约] 空图退化兼容：未 seed 节点(next_node_id==0)时，active_nodes=(0,embedding_dim)，
        #   下方注意力 matmul(input_features, fused.T) 会因空节点维 0 + 输入维不匹配而崩溃
        #   (matmul (B,d)@(embedding_dim,0))。空图=尚无知识节点，语义上应恒等透传输入特征
        #   (不叠加 mind_features)，使诊断/装配在未 seed 时不崩。已 seed 节点时走下方原图融合语义，行为不变。
        if self.next_node_id == 0:
            empty_fused = torch.zeros(
                0, self.embedding_dim, device=input_features.device,
                dtype=input_features.dtype)
            return input_features, empty_fused

        active_nodes = self.node_embeddings[:self.next_node_id]
        active_edges = self.edge_weights[:self.next_node_id,
                                         :self.next_node_id]

        propagated = torch.matmul(
            F.softmax(active_edges, dim=-1),
            active_nodes
        )

        fused = self.fusion_layer(
            torch.cat([active_nodes, propagated], dim=-1)
        )

        if input_features.dim() == 3:
            similarity = torch.matmul(
                input_features,
                fused.transpose(0, 1)
            )
            attention_weights = F.softmax(similarity, dim=-1)
            mind_features = torch.matmul(attention_weights, fused)

            enhanced = input_features + 0.1 * mind_features

        elif input_features.dim() == 2:
            similarity = torch.matmul(
                input_features,
                fused.transpose(0, 1)
            )
            attention_weights = F.softmax(similarity, dim=-1)
            mind_features = torch.matmul(attention_weights, fused)

            enhanced = input_features + 0.1 * mind_features

        else:
            enhanced = input_features

        return enhanced, fused

    def query(self, concept: str) -> Optional[torch.Tensor]:
        """查询概念嵌入"""
        if concept in self.node_registry:
            node_id = self.node_registry[concept]
            return self.node_embeddings[node_id]
        return None

    def get_related_concepts(self, concept: str,
                             top_k: int = 5) -> List[Tuple[str, float]]:
        """获取相关概念"""
        if concept not in self.node_registry:
            return []

        node_id = self.node_registry[concept]
        edge_scores = self.edge_weights[node_id, :self.next_node_id]

        top_indices = torch.topk(edge_scores, min(
            top_k, self.next_node_id)).indices

        results = []
        for idx in top_indices:
            idx = idx.item()
            for name, nid in self.node_registry.items():
                if nid == idx and name != concept:
                    results.append((name, edge_scores[idx].item()))

        return sorted(results, key=lambda x: x[1], reverse=True)[:top_k]

    def get_subgraph(self, root_concept: str,
                     depth: int = 2) -> Dict[str, Any]:
        """获取子图结构"""
        if root_concept not in self.node_registry:
            return {}

        visited = set()
        subgraph = {'nodes': [], 'edges': []}

        def traverse(name: str, current_depth: int):
            if current_depth > depth or name in visited:
                return

            visited.add(name)
            node_id = self.node_registry[name]
            subgraph['nodes'].append({
                'name': name,
                'id': node_id,
                'type': self.node_types.get(node_id, 'unknown')
            })

            related = self.get_related_concepts(name, top_k=10)
            for rel_name, weight in related:
                if rel_name not in visited:
                    subgraph['edges'].append({
                        'source': name,
                        'target': rel_name,
                        'weight': weight
                    })
                if current_depth < depth:
                    traverse(rel_name, current_depth + 1)

        traverse(root_concept, 0)
        return subgraph

    def export_mind_map(self) -> Dict[str, Any]:
        """导出思维导图"""
        return {
            'nodes': {
                name: {
                    'id': nid,
                    'type': self.node_types.get(nid, 'unknown'),
                    'embedding': self.node_embeddings[nid].detach().cpu().numpy()
                }
                for name, nid in self.node_registry.items()
            },
            'edges': self.edge_weights[:self.next_node_id, :self.next_node_id].detach().cpu().numpy(),
            'num_nodes': self.next_node_id,
            'embedding_dim': self.embedding_dim
        }

    def import_mind_map(self, data: Dict[str, Any]):
        """导入思维导图"""
        for name, node_info in data.get('nodes', {}).items():
            nid = node_info['id']
            self.node_registry[name] = nid
            self.node_types[nid] = node_info['type']
            if 'embedding' in node_info:
                with torch.no_grad():
                    self.node_embeddings[nid] = torch.tensor(
                        node_info['embedding'])

        if 'edges' in data:
            num_edges = min(len(data['edges']), self.max_nodes)
            with torch.no_grad():
                self.edge_weights[:num_edges, :num_edges] = torch.tensor(
                    data['edges'][:num_edges, :num_edges])

        self.next_node_id = max(self.node_registry.values()) + \
            1 if self.node_registry else 0

    def prune_inactive_nodes(self, activation_threshold: float = 0.1):
        """剪枝不活跃节点"""
        inactive_nodes = []
        for name, nid in self.node_registry.items():
            embedding_norm = self.node_embeddings[nid].norm().item()
            edge_sum = self.edge_weights[nid,
                                         :self.next_node_id].abs().sum().item()
            if embedding_norm < activation_threshold and edge_sum < activation_threshold:
                inactive_nodes.append(name)

        for name in inactive_nodes:
            del self.node_registry[name]
