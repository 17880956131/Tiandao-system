# -*- coding: utf-8 -*-
"""
liquid subpackage
"""

import importlib
import logging
_logger = logging.getLogger(__name__)

_class_module_map = {
    'DEFAULT_ENTITY_DIM': 'variants.cognitive_bridge',
    'DEFAULT_RELATION_DIM': 'variants.cognitive_bridge',
    'DEFAULT_STATE_DIM': 'variants.cognitive_bridge',
    'EntityState': 'variants.cognitive_bridge',
    'HorizontalLiquidNeurons': 'variants.horizontal',
    'IncrementalPCA': 'variants.pca',
    'LATERAL_EXCITATION_STRENGTH': 'variants.cognitive_bridge',
    'LATERAL_INHIBITION_STRENGTH': 'variants.cognitive_bridge',
    'LIF_RESET_V': 'variants.cognitive_bridge',
    'LIF_REST_V': 'variants.cognitive_bridge',
    'LIF_TAU_M': 'variants.cognitive_bridge',
    'LIF_TAU_REF': 'variants.cognitive_bridge',
    'LIF_THRESHOLD': 'variants.cognitive_bridge',
    'LateralConnectionMatrix': 'variants.cognitive_bridge',
    'LiquidCognitiveBridge': 'variants.cognitive_bridge',
    'LiquidCoordinationEngine': 'variants.coordination',
    'LiquidNeuronSystem': 'variants.neurons',
    'MAX_WEIGHT': 'variants.cognitive_bridge',
    'MIN_WEIGHT': 'variants.cognitive_bridge',
    'MembranePotentialDynamics': 'variants.cognitive_bridge',
    'STDP_A_MINUS': 'variants.cognitive_bridge',
    'STDP_A_PLUS': 'variants.cognitive_bridge',
    'STDP_TAU_POST': 'variants.cognitive_bridge',
    'STDP_TAU_PRE': 'variants.cognitive_bridge',
    'SpikeEvent': 'variants.cognitive_bridge',
    'VerticalLiquidNeurons': 'variants.vertical',
    'logger': 'variants.cognitive_bridge',
}

__all__ = [
    'DEFAULT_ENTITY_DIM',
    'DEFAULT_RELATION_DIM',
    'DEFAULT_STATE_DIM',
    'EntityState',
    'HorizontalLiquidNeurons',
    'IncrementalPCA',
    'LATERAL_EXCITATION_STRENGTH',
    'LATERAL_INHIBITION_STRENGTH',
    'LIF_RESET_V',
    'LIF_REST_V',
    'LIF_TAU_M',
    'LIF_TAU_REF',
    'LIF_THRESHOLD',
    'LateralConnectionMatrix',
    'LiquidCognitiveBridge',
    'LiquidCoordinationEngine',
    'LiquidNeuronSystem',
    'MAX_WEIGHT',
    'MIN_WEIGHT',
    'MembranePotentialDynamics',
    'STDP_A_MINUS',
    'STDP_A_PLUS',
    'STDP_TAU_POST',
    'STDP_TAU_PRE',
    'SpikeEvent',
    'VerticalLiquidNeurons',
    'logger',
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
