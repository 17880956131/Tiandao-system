# -*- coding: utf-8 -*-
"""
统一注意力机制 - 跨模态注意力

从 unified_attention.py 拆分，处理跨模态注意力逻辑
"""

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
try:
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception as e:
    _logger.debug("crossmodal 执行失败: %s", e)
    TORCH_AVAILABLE = False


class EnhancedCrossModalAttention(BaseModule):
    """增强的跨模态注意力机制"""

    def __init__(self, feature_dim: int, num_heads: int = 8):
        if TORCH_AVAILABLE:
            super().__init__()

        self.feature_dim = feature_dim
        self.num_heads = num_heads

        if TORCH_AVAILABLE:
            self.multihead_attention = nn.MultiheadAttention(
                embed_dim=feature_dim,
                num_heads=num_heads,
                dropout=0.1,
                batch_first=True
            )

            self.inter_modality_attention = nn.MultiheadAttention(
                embed_dim=feature_dim,
                num_heads=num_heads,
                dropout=0.1,
                batch_first=True
            )

    def forward(self, modality_features):
        """前向传播 - 增强的跨模态注意力"""
        if not TORCH_AVAILABLE:
            return modality_features, {}

        self_attended, self_attn_weights = self.multihead_attention(
            modality_features, modality_features, modality_features
        )

        inter_attended, inter_attn_weights = self.inter_modality_attention(
            modality_features, modality_features, modality_features
        )

        enhanced_features = (self_attended + inter_attended) / 2

        return enhanced_features, {
            'self_attention_weights': self_attn_weights,
            'inter_modality_weights': inter_attn_weights
        }
