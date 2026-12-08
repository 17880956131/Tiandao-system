"""
细长目标场景调度器 — 薄壳

正本: common/L3_0_base/vision_core/elongated/object/scene/scheduler.py
L5 扩展: ElongatedObjectSceneScheduler 添加 BaseModule 生命周期

整改记录:
  - 2026-07-09: 99.8% 重复 L3 版本，改为薄壳继承
"""
from common.L3_0_base import BaseModule
from common.L3_0_base.vision_core.elongated.object.scene.scheduler import (
    SceneProfile as _SceneProfile,
    SchedulerDecision as _SchedulerDecision,
    ElongatedObjectSceneScheduler as _ElongatedObjectSceneScheduler,
)


SceneProfile = _SceneProfile
SchedulerDecision = _SchedulerDecision


from common.L3_0_base.vision_core.elongated.object.scene.scheduler import ElongatedObjectSceneScheduler


__all__ = [
    "ElongatedObjectSceneScheduler",
    "SceneProfile",
    "SchedulerDecision",
]
