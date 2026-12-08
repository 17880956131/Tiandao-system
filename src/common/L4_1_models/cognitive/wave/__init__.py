# -*- coding: utf-8 -*-
"""
wave subpackage
"""

import importlib
import logging
_logger = logging.getLogger(__name__)

_class_module_map = {
    'AppleCognitionModel': 'analyzer',
    'CorticalTravelingWaveBelt': 'cortical_traveling_belt',
    'CorticalWaveBeltAdapter': 'cortical_adapter',
    'FrequencyFluctuationDecoder': 'frequency_fluctuation',
    'TravelingWaveState': 'cortical_traveling_belt',
    'WaveAnalyzer': 'analyzer',
    'WaveData': 'analyzer',
    'WaveType': 'analyzer',
    'WaveVisualizer': 'visualizer',
    'WavefrontSnapshot': 'cortical_traveling_belt',
    'analyzer': 'analyzer',
    'visualizer': 'visualizer',
}

__all__ = [
    'AppleCognitionModel',
    'CorticalTravelingWaveBelt',
    'CorticalWaveBeltAdapter',
    'FrequencyFluctuationDecoder',
    'TravelingWaveState',
    'WaveAnalyzer',
    'WaveData',
    'WaveType',
    'WaveVisualizer',
    'WavefrontSnapshot',
    'create_wave_analyzer',
    'create_wave_visualizer',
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
