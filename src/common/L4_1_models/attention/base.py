# -*- coding: utf-8 -*-
"""
统一注意力机制 - 整合主模块

整合 attn_hardware、attn_residual、attn_fourhead、attn_crossmodal、attn_transformer、attn_performance
"""


from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception as e:
    _logger.debug("base 执行失败: %s", e)
    TORCH_AVAILABLE = False

from .utils.hardware import HardwareOptimizationConfig
from .utils.residual import AttentionResidual
from .factory import create_attention_component

hardware_config = HardwareOptimizationConfig()

# [P47-V2] 修复：删除幽灵自导入（from ...attention.base import UnifiedAttention）
# UnifiedAttention 从未在 base.py 定义（历史拆分遗留，映射指向不存在的 attention/main.py），
# 该自导入导致任何导入 attention.base 的场景触发循环导入 ImportError。

__all__ = [
    "HardwareOptimizationConfig",
    "AttentionResidual",
    "hardware_config",
]