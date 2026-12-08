# -*- coding: utf-8 -*-
"""子空间对齐器"""

import torch
import torch.nn as nn
from typing import List, Optional


from common.L3_0_base import BaseModule
class SubspaceAlignment(BaseModule):
    """子空间对齐器 - 使用对比学习对齐多个模型到统一子空间"""

    def __init__(self, subspace, temperature: float = 0.07):
        self.subspace = subspace
        self.temperature = temperature
        self.align_loss_fn = nn.CrossEntropyLoss()

    def compute_alignment_loss(self, model_features: List[torch.Tensor],
                              labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        if len(model_features) < 2:
            return torch.tensor(0.0)
        projected = [self.subspace.project_to_subspace(feat, self.subspace.__class__.__name__).squeeze(1)
                     for feat in model_features]
        features = torch.cat(projected, dim=0)
        batch_size = features.shape[0] // len(model_features)
        if labels is None:
            labels = torch.arange(batch_size).repeat(len(model_features))
        similarity = torch.matmul(features, features.T) / self.temperature
        mask = torch.eye(batch_size * len(model_features), dtype=torch.bool)
        similarity = similarity.masked_fill(mask, -1e9)
        return self.align_loss_fn(similarity, labels)
