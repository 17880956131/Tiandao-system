# -*- coding: utf-8 -*-
"""概念矩阵存储 — 核心初始化和概念管理"""

import torch
import torch.nn as nn
from typing import Dict, List


from common.L3_0_base import BaseModule
class ConceptStorageCore(BaseModule):
    """概念矩阵存储核心 — 初始化、添加概念、检索"""

    def init_storage(self, input_dim=100, hidden_dim=256, concept_dim=64, num_concepts=1000):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.concept_dim = concept_dim
        self.num_concepts = num_concepts
        self.concept_counter = 0
        self.concept_subnetworks: Dict[str, nn.Module] = {}
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, input_dim)
        self.unified_matrix = nn.Parameter(torch.randn(num_concepts, concept_dim, concept_dim) * 0.02)
        self.concept_embeddings = nn.Parameter(torch.randn(num_concepts, concept_dim) * 0.02)

    def add_concept(self, name: str, data: torch.Tensor) -> int:
        if name in self.concept_subnetworks:
            return self.concept_subnetworks[name].get('index', -1)
        if self.concept_counter >= self.num_concepts:
            return -1
        idx = self.concept_counter
        self.concept_counter += 1
        with torch.no_grad():
            projected = self.input_projection(data.float())
            self.concept_embeddings[idx] = projected[:self.concept_dim]
            self.unified_matrix[idx] = torch.outer(
                self.concept_embeddings[idx], self.concept_embeddings[idx])
        subnet = nn.Sequential(nn.Linear(self.concept_dim, self.hidden_dim),
                               nn.ReLU(), nn.Linear(self.hidden_dim, self.concept_dim))
        self.concept_subnetworks[name] = {'module': subnet, 'index': idx}
        return idx

    def get_concept(self, name: str) -> torch.Tensor:
        if name in self.concept_subnetworks:
            idx = self.concept_subnetworks[name]['index']
            return self.concept_embeddings[idx].detach().clone()
        return torch.zeros(self.concept_dim)

    def update_concept(self, name: str, data: torch.Tensor):
        if name in self.concept_subnetworks:
            idx = self.concept_subnetworks[name]['index']
            with torch.no_grad():
                projected = self.input_projection(data.float())
                self.concept_embeddings[idx] = 0.9 * self.concept_embeddings[idx] \
                    + 0.1 * projected[:self.concept_dim]
                self.unified_matrix[idx] = torch.outer(
                    self.concept_embeddings[idx], self.concept_embeddings[idx])

    def compute_similarity(self, concept_a: str, concept_b: str) -> float:
        emb_a = self.get_concept(concept_a)
        emb_b = self.get_concept(concept_b)
        if emb_a.norm() == 0 or emb_b.norm() == 0:
            return 0.0
        return float(torch.cosine_similarity(emb_a.unsqueeze(0), emb_b.unsqueeze(0)))

    def search_similar(self, query: torch.Tensor, top_k: int = 5) -> List[tuple]:
        projected = self.input_projection(query.float())[:self.concept_dim]
        similarities = torch.cosine_similarity(
            projected.unsqueeze(0), self.concept_embeddings[:self.concept_counter], dim=1)
        top_indices = torch.topk(similarities, min(top_k, self.concept_counter))
        return [(int(i), float(s)) for i, s in zip(top_indices.indices, top_indices.values)]
