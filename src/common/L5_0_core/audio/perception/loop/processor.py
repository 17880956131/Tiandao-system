"""
audio_perception_loop_processor.py - 声觉感知循环

包含：
- AcousticPerceptionLoop 类（环境音→模型生成→TTS输出）
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L5_0_core.audio.perception.loop.types import (
    _compute_acoustic_features,
    _generate_synthetic_audio,
    _HAS_SD,
    _resolve_system,
    _SIL_TYPES,
)
from common.L1_0_definitions.constants.path_constants import config_get as configuration_get

_logger = get_logger("acoustic_perception")

# 延迟导入 sounddevice（避免顶部导入失败）
_sd = None


def _get_sd():
    global _sd
    if _sd is None:
        try:
            import sounddevice as sd
            _sd = sd
        except ImportError as e:
            _logger.debug("_get_sd 操作失败: %s", e)
    return _sd


from common.L4_0_engines.cognitive.perception.loops.audio import AcousticPerceptionLoop


__all__ = ["AcousticPerceptionLoop"]
