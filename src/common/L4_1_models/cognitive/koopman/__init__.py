# -*- coding: utf-8 -*-
"""
koopman subpackage
"""

import importlib
import logging
_logger = logging.getLogger(__name__)

_class_module_map = {
    'ActionProjector': 'action_space',
    'ActionVector': 'action_space',
    'DEFAULT_INTENTS': 'intent_mapper',
    'KoopmanActionSpace': 'action_space',
    'KoopmanIntentMapper': 'intent_mapper',
    'KoopmanMPC': 'mpc',
    'KoopmanSNNReadout': 'snn_readout',
    'benchmark': 'action_space',
}

__all__ = [
    'ActionProjector',
    'ActionVector',
    'DEFAULT_INTENTS',
    'KoopmanActionSpace',
    'KoopmanIntentMapper',
    'KoopmanMPC',
    'KoopmanSNNReadout',
    'benchmark',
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
