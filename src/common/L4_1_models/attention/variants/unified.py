# -*- coding: utf-8 -*-
"""
向后兼容层 - 统一注意力机制

原始文件已拆分为:
  attn_hardware.py、attn_residual.py、attn_fourhead.py、attn_crossmodal.py
  attn_transformer.py、attn_performance.py、attn_main.py
"""

import torch
import logging
_logger = logging.getLogger(__name__)

TORCH_AVAILABLE = torch is not None

from common.L4_1_models.attention.base import (
    HardwareOptimizationConfig,
    AttentionResidual,
    # [P47-V2] UnifiedAttention 为历史幽灵符号（base.py 从未定义），已从 base.py
    # 移除自导入；此处同步移除连带死引用。
    hardware_config,
)
from common.L4_1_models.attention.variants.fourhead import (
    OptimizedFourHeadAttention,
)

from common.L4_1_models.attention.utils.residual import AttentionResidual as AttnResidual

from common.L4_1_models.attention.factory import get_attention_class
AttnFourHead = get_attention_class("optimized_four_head_attention")

import importlib
_att_transformer_mod = importlib.import_module("common.L4_1_models.attention.variants.transformer")
AttnResTransformerLayer = getattr(_att_transformer_mod, "AttnResTransformerLayer")
AttnResTransformer = getattr(_att_transformer_mod, "AttnResTransformer")

try:
    from common.L4_1_models.attention.utils.performance import (
        analyze_attention_performance,
        compare_with_baseline,
    )
except ImportError as e:
    _logger.debug("unified 执行失败: %s", e)
    analyze_attention_performance = None
    compare_with_baseline = None

__all__ = [
    'TORCH_AVAILABLE',
    'HardwareOptimizationConfig',
    'AttentionResidual',
    'AttnResidual',
    'OptimizedFourHeadAttention',
    'AttnFourHead',
    # [P47-V2] 移除幽灵符号 UnifiedAttention
    'hardware_config',
    'AttnResTransformerLayer',
    'AttnResTransformer',
    'analyze_attention_performance',
    'compare_with_baseline',
]
