# -*- coding: utf-8 -*-
"""
概念图集成模块 - Concept Graph Integration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any


class ConceptGraphIntegration(nn.Module):
    """概念图集成层:连接MindMap和Transformer的桥梁"""

    def __init__(self, concept_dim: int, hidden_dim: int, num_concepts: int):
        super().__init__()
        self.concept_dim = concept_dim
        self.hidden_dim = hidden_dim
        self.num_concepts = num_concepts

        self.concept_embeddings = nn.Parameter(
            torch.randn(num_concepts, concept_dim)
        )

        self.relation_matrix = nn.Parameter(
            torch.randn(num_concepts, num_concepts)
        )

        self.projection = nn.Sequential(
            nn.Linear(concept_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            batch_first=True
        )

        self.concept_registry = {}
        self.relation_types = {}
        self.activation_history = []

    def register_concept(self, name: str, concept_id: int,
                         embedding: Optional[torch.Tensor] = None):
        """注册新概念"""
        self.concept_registry[name] = {
            'id': concept_id,
            'embedding': embedding,
            'activation_count': 0
        }

        if embedding is not None:
            with torch.no_grad():
                self.concept_embeddings[concept_id] = embedding

    def add_relation(self, source: str, target: str,
                     relation_type: str, weight: float = 1.0):
        """添加概念间关系"""
        if source not in self.concept_registry or target not in self.concept_registry:
            raise ValueError(f"概念未注册: {source} 或 {target}")

        src_id = self.concept_registry[source]['id']
        tgt_id = self.concept_registry[target]['id']

        if relation_type not in self.relation_types:
            self.relation_types[relation_type] = []

        self.relation_types[relation_type].append((src_id, tgt_id))

        with torch.no_grad():
            self.relation_matrix[src_id, tgt_id] = weight

    def forward(self, features: torch.Tensor,
                concept_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播"""
        projected_concepts = self.projection(self.concept_embeddings)

        enhanced_features = self._integrate_concepts(
            features, projected_concepts)

        relation_aware = self._apply_relations(enhanced_features)

        attended_features, attn_weights = self.attention(
            relation_aware, relation_aware, relation_aware,
            key_padding_mask=concept_mask
        )

        self.activation_history.append(attn_weights.detach())

        return attended_features, attn_weights

    def _integrate_concepts(self, features: torch.Tensor,
                            concepts: torch.Tensor) -> torch.Tensor:
        """将概念信息集成到特征中"""
        features.size(0)

        concept_weights = F.softmax(
            torch.einsum('bcd,nd->bcn', features, concepts),
            dim=-1
        )

        concept_context = torch.einsum(
            'bcn,nd->bcd', concept_weights, concepts)

        return features + 0.1 * concept_context

    def _apply_relations(self, features: torch.Tensor) -> torch.Tensor:
        """应用概念间关系"""
        relation_weights = F.softmax(self.relation_matrix, dim=-1)

        relation_features = torch.einsum(
            'nd,nm->md',
            features.mean(dim=0),
            relation_weights
        )

        relation_features = relation_features.unsqueeze(0).expand_as(features)

        return features + 0.05 * relation_features

    def _resize_features(self, features: torch.Tensor,
                         target_dim: int) -> torch.Tensor:
        """调整特征维度"""
        current_dim = features.size(-1)

        if current_dim == target_dim:
            return features

        if current_dim > target_dim:
            return features[..., :target_dim]

        padded = torch.zeros(
            *features.shape[:-1], target_dim,
            device=features.device, dtype=features.dtype
        )
        padded[..., :current_dim] = features
        return padded

    def get_concept_embedding(self, concept_name: str) -> Optional[torch.Tensor]:
        """获取概念嵌入"""
        if concept_name in self.concept_registry:
            concept_id = self.concept_registry[concept_name]['id']
            return self.concept_embeddings[concept_id]
        return None

    def get_relation_strength(self, source: str, target: str) -> float:
        """获取关系强度"""
        if source in self.concept_registry and target in self.concept_registry:
            src_id = self.concept_registry[source]['id']
            tgt_id = self.concept_registry[target]['id']
            return self.relation_matrix[src_id, tgt_id].item()
        return 0.0

    def get_active_concepts(self, threshold: float = 0.5) -> List[str]:
        """获取当前活跃的概念"""
        if not self.activation_history:
            return []

        last_activations = self.activation_history[-1]
        avg_activations = last_activations.mean(dim=0)

        active_ids = torch.where(avg_activations > threshold)[0].tolist()

        active_concepts = []
        for name, info in self.concept_registry.items():
            if info['id'] in active_ids:
                active_concepts.append(name)

        return active_concepts

    def update_concept(self, name: str,
                       new_embedding: Optional[torch.Tensor] = None):
        """更新概念"""
        if name not in self.concept_registry:
            raise ValueError(f"概念未注册: {name}")

        concept_id = self.concept_registry[name]['id']

        if new_embedding is not None:
            with torch.no_grad():
                self.concept_embeddings[concept_id] = new_embedding

        self.concept_registry[name]['activation_count'] += 1

    def export_concept_graph(self) -> Dict[str, Any]:
        """导出概念图结构"""
        return {
            'concepts': {
                name: {
                    'id': info['id'],
                    'activation_count': info['activation_count']
                }
                for name, info in self.concept_registry.items()
            },
            'relations': {
                rtype: [(self._id_to_name(s), self._id_to_name(t))
                        for s, t in pairs]
                for rtype, pairs in self.relation_types.items()
            },
            'embeddings': self.concept_embeddings.detach().cpu().numpy(),
            'relation_matrix': self.relation_matrix.detach().cpu().numpy()
        }

    def _id_to_name(self, concept_id: int) -> str:
        """ID转概念名称"""
        for name, info in self.concept_registry.items():
            if info['id'] == concept_id:
                return name
        return f"unknown_{concept_id}"
