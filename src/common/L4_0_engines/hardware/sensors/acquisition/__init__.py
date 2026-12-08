# -*- coding: utf-8 -*-
"""
传感器采集模块
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

_ACQUISITION_CACHE: dict = {}


def __getattr__(name: str):
    if name == "SensorAcquisitionOrchestrator":
        if name not in _ACQUISITION_CACHE:
            try:
                _mod = __import__(
                    "common.L4_0_engines.hardware.sensors.acquisition.orchestrator",
                    fromlist=[name],
                )
                _ACQUISITION_CACHE[name] = getattr(_mod, name)
            except ImportError as e:
                _logger.debug("__getattr__ 执行失败: %s", e)
                raise AttributeError(
                    f"无法加载 SensorAcquisitionOrchestrator，"
                    f"请确保 common.L4_0_engines.hardware.sensors.acquisition.orchestrator 可用"
                ) from None
        return _ACQUISITION_CACHE[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SensorAcquisitionOrchestrator",
]
