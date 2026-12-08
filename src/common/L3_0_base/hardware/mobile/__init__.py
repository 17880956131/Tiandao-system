# -*- coding: utf-8 -*-
"""P195 手机具身智能 - 移动端硬件抽象包

提供：
  - body_states: 五层状态数据结构（SensorState/DeviceState/OSState/EnvironmentState/ActionState/WorldState）
  - cognitive_scheduler: 认知调度器（事件驱动+功耗优化+自适应维度切换）
  - mobile_body_api: Mobile Body API（抽象基类+PC端模拟实现）

创建：2026-09-07
"""
from .body_states import (
    ActionState, ActionStatus, CognitiveMode, DeviceState,
    DetectedObject, DetectedSound, EnvironmentState, IMUData,
    LocationData, NotificationData, OSState, SensorState, WorldState,
)
from .cognitive_scheduler import (
    CognitiveScheduler, CognitiveMode as SchedulerCognitiveMode,
    ModeConfig, SchedulerThresholds, SensorEvent, DEFAULT_MODE_CONFIGS,
)
from .mobile_body_api import (
    ActionExecutor, MobileBodyAPI, PCMockActionExecutor, PCMockMobileBody,
)
# 具身认知引擎（torch依赖，无torch环境降级为None，不阻断系统侧运行）
try:
    from .embodied_cognitive_engine import (
        EmbodiedCognitiveEngine, VisualEncoder, AudioEncoder,
        MotionEncoder, DeviceStateEncoder, MultimodalFusion, ActionDecisionHead,
    )
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - 无torch环境（Termux等）
    EmbodiedCognitiveEngine = None  # type: ignore
    VisualEncoder = AudioEncoder = MotionEncoder = None  # type: ignore
    DeviceStateEncoder = MultimodalFusion = ActionDecisionHead = None  # type: ignore
    _TORCH_AVAILABLE = False

__all__ = [
    # 状态
    "WorldState", "SensorState", "DeviceState", "OSState",
    "EnvironmentState", "ActionState", "ActionStatus", "CognitiveMode",
    "IMUData", "LocationData", "NotificationData",
    "DetectedObject", "DetectedSound",
    # 调度器
    "CognitiveScheduler", "SensorEvent", "ModeConfig",
    "SchedulerThresholds", "DEFAULT_MODE_CONFIGS",
    # Body API
    "MobileBodyAPI", "ActionExecutor",
    "PCMockMobileBody", "PCMockActionExecutor",
    # 具身认知引擎
    "EmbodiedCognitiveEngine", "VisualEncoder", "AudioEncoder",
    "MotionEncoder", "DeviceStateEncoder", "MultimodalFusion", "ActionDecisionHead",
    "_TORCH_AVAILABLE",
]
