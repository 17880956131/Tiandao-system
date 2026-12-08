# -*- coding: utf-8 -*-
"""
统一注意力机制 - 四头注意力变体

提供 OptimizedFourHeadAttention 类，供 AutoDiscoverVariantFactory 自动发现。
变体名: optimized_four_head_attention
"""

import math
from typing import Optional

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except Exception as e:
    _logger.debug("fourhead 执行失败: %s", e)
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class OptimizedFourHeadAttention(nn.Module):
        """优化版四头注意力 — Q+K+V+I(意图) 四头机制

        委托到 FourHeadAttention(compat.py)，确保唯一真相源。
        此类注册到 attention variants 工厂，供 create_attention_component() 使用。
        """

        def __init__(self, d_model: int = 512, d_k: int = 64, num_heads: int = 8,
                     dropout: float = 0.1, **kwargs):
            super().__init__()
            from common.L4_1_models.transformer.four.head.compat import FourHeadAttention
            self._inner = FourHeadAttention(
                d_model=d_model, d_k=d_k, num_heads=num_heads,
                dropout=dropout, **kwargs
            )

        def forward(self, x, mask=None, **kwargs):
            return self._inner(x, mask=mask, **kwargs)

        def extra_repr(self) -> str:
            return f"variant=optimized_four_head_attention, delegate=FourHeadAttention"

else:
    # 无 torch 环境下的占位
    class OptimizedFourHeadAttention(BaseModule):
        def __init__(self, **kwargs):
            super().__init__()
            raise RuntimeError("PyTorch not available for OptimizedFourHeadAttention")
