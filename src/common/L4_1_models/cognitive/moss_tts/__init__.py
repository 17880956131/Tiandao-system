# -*- coding: utf-8 -*-
"""
moss_tts subpackage
"""

import importlib
import logging
_logger = logging.getLogger(__name__)

_class_module_map = {
    'MOSSTTS_START_DOCSTRING': 'architecture',
    'MossTTSConfig': 'config',
    'MossTTSModel': 'architecture',
    'MossTTSVoiceComponent': 'component',
    'MossTTSOutputWithPast': 'types',
    'MossTTSPreTrainedModel': 'architecture',
    'apply_de_delay_pattern': 'utils',
    'apply_delay_pattern': 'utils',
    'apply_repetition_penalty_delay_pattern': 'utils',
    'apply_top_k': 'utils',
    'apply_top_p': 'utils',
    'apply_top_p_optimized': 'utils',
    'find_last_equal_C': 'utils',
    'logger': 'architecture',
    'loudness_normalize': 'utils',
    'sample_token': 'utils',
}

__all__ = [
    'MOSSTTS_START_DOCSTRING',
    'MossTTSConfig',
    'MossTTSModel',
    'MossTTSVoiceComponent',
    'MossTTSOutputWithPast',
    'MossTTSPreTrainedModel',
    'apply_de_delay_pattern',
    'apply_delay_pattern',
    'apply_repetition_penalty_delay_pattern',
    'apply_top_k',
    'apply_top_p',
    'apply_top_p_optimized',
    'find_last_equal_C',
    'logger',
    'loudness_normalize',
    'sample_token',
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
