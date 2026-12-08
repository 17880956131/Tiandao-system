# -*- coding: utf-8 -*-
"""
attention subpackage
"""

import importlib

# factory 函数（非延迟加载，直接导出）
from common.L4_1_models.attention.factory import (
    create_attention_component,
    get_attention_class,
    list_attention_variants,
    get_attention_factory,
)
import logging
_logger = logging.getLogger(__name__)

_class_module_map = {
    'AttentionResidual': 'main',
    'AttentionResidualModel': 'residuals_cpu',
    'AttnFourHead': 'unified',
    'AttnResTransformer': 'main',
    'AttnResTransformerLayer': 'main',
    'AttnResidual': 'unified',
    'EnhancedCrossModalAttention': 'crossmodal',
    'HardwareOptimizationConfig': 'hardware',
    'OptimizedFourHeadAttention': 'fourhead',
    'TORCH_AVAILABLE': 'unified',
    'UnifiedAttention': 'main',
    'performance': 'main',
    'compare_with_baseline': 'main',
    'create_attn_res_model': 'residuals_cpu',
    'create_default_attn_res_model': 'residuals_cpu',
    'hardware_config': 'main',
    'logger': 'residuals_cpu',
}

__all__ = [
    'AttentionResidual',
    'AttentionResidualModel',
    'AttnFourHead',
    'AttnResTransformer',
    'AttnResTransformerLayer',
    'AttnResidual',
    'EnhancedCrossModalAttention',
    'HardwareOptimizationConfig',
    'OptimizedFourHeadAttention',
    'TORCH_AVAILABLE',
    'UnifiedAttention',
    'analyze_attention_performance',
    'compare_with_baseline',
    'create_attn_res_model',
    'create_default_attn_res_model',
    'hardware_config',
    'logger',
    # factory 函数
    'create_attention_component',
    'get_attention_class',
    'list_attention_variants',
    'get_attention_factory',
]

def __getattr__(name):
    """延迟加载"""
    if name in _class_module_map:
        module_name = _class_module_map[name]
        module = importlib.import_module(f"{__name__}.{module_name}")
        return getattr(module, name)

    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ImportError as e:
        _logger.debug("__getattr__ 执行失败: %s", e)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
