# -*- coding: utf-8 -*-
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
from enum import Enum


# ═══════════════════════════════════════════════════════
# 1. DeviceFactory 设备平台相关类型
# ═══════════════════════════════════════════════════════
class DevicePlatform(str, Enum):
    """Open-AutoGLM DeviceType"""
    CPU = "cpu"
    GPU_CUDA = "gpu_cuda"
    APPLE_SILICON = "apple"
    EMBEDDED = "embedded"
    HYBRID = "hybrid"


@dataclass
class DeviceCapability:
    """设备能力描述"""
    platform: DevicePlatform
    memory_gb: float = 8.0
    has_tensorrt: bool = False
    has_mlx: bool = False
    has_cuda: bool = False
    max_resolution: Tuple[int, int] = (1920, 1080)
    supported_ops: List[str] = field(default_factory=list)
    CPU_GPU: 'Any' = None
    CPU_GPU_NPU: 'Any' = None
    CPU_NPU: 'Any' = None
    CPU_ONLY: 'Any' = None
    NONE: 'Any' = None


# ═══════════════════════════════════════════════════════
# 2. Action 类型系统 (Open-AutoGLM handler.py)
# ═══════════════════════════════════════════════════════
from common.L0_0_adapters.hardware.device_factory import ActionResult


class AutoGLMActionType(str, Enum):
    """Open-AutoGLM 13种操作类型 → Tiandao 映射"""
    TAP = "tap"
    SWIPE = "swipe"
    LONG_PRESS = "long_press"
    DOUBLE_TAP = "double_tap"
    TYPE_TEXT = "type"
    LAUNCH = "launch"
    BACK = "back"
    HOME = "home"
    WAIT = "wait"
    NOTE = "note"
    INTERACT = "interact"
    VERIFY = "verify"
    FINISH = "finish"
    TAKE_OVER = "take_over"


# ═══════════════════════════════════════════════════════
# 3. Agent Loop 步骤结果
# ═══════════════════════════════════════════════════════
@dataclass
class AutoGLMStepResult:
    """Open-AutoGLM 单步执行结果"""
    finished: bool
    action: str = ""
    message: str = ""
    thinking: str = ""
    step: int = 0
    duration_ms: float = 0.0


# ═══════════════════════════════════════════════════════
# 4. 时序配置 (Open-AutoGLM timing.py)
# ═══════════════════════════════════════════════════════
@dataclass
class TimingConfig:
    """Open-AutoGLM 三级时序 — 环境变量可覆盖"""
    tap_delay_s: float = 1.0
    swipe_delay_s: float = 1.0
    launch_delay_s: float = 2.0
    back_delay_s: float = 0.5
    home_delay_s: float = 0.5
    keyboard_switch_s: float = 1.0
    keyboard_restore_s: float = 1.0
    screenshot_delay_s: float = 0.3

    @classmethod
    def from_env(cls) -> 'TimingConfig':
        """Open-AutoGLM: 从环境变量覆写"""

        def _env_float(key, default):
            val = os.environ.get(key, "")
            return float(val) if val else default

        return cls(
            tap_delay_s=_env_float("TIANDAO_TAP_DELAY", 1.0),
            swipe_delay_s=_env_float("TIANDAO_SWIPE_DELAY", 1.0),
            launch_delay_s=_env_float("TIANDAO_LAUNCH_DELAY", 2.0),
            back_delay_s=_env_float("TIANDAO_BACK_DELAY", 0.5),
            home_delay_s=_env_float("TIANDAO_HOME_DELAY", 0.5),
            keyboard_switch_s=_env_float("TIANDAO_KEYBOARD_SWITCH_DELAY", 1.0),
            keyboard_restore_s=_env_float("TIANDAO_KEYBOARD_RESTORE_DELAY", 1.0),
            screenshot_delay_s=_env_float("TIANDAO_SCREENSHOT_DELAY", 0.3),
        )
