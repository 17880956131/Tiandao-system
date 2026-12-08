# DEPRECATED: Use common.L3_0_base.base.world.model instead.
# This file kept for backward compatibility with engines/modeling/models/world_model/.
"""
世界模型统一接口定义 — 向后兼容层（re-export 桥接壳）

2026-08-14（[代码库独立审计登记与规则更新专项方案](../../../../../docs/design/代码库独立审计登记与规则更新专项方案.md) §2.2.4）：
- IWorldModel 早已统一到 common.L3_0_base.base.model.interface
- IPerceptionComponent / IPhysicsComponent / ICognitiveComponent /
  IAlignmentComponent 4 个组件接口本次下沉到 common.L3_0_base.base.world.model
  （规则 C：接口/基类统一到 L3，L4 不定义抽象契约）
- 本文件保留为 re-export 桥接壳，向后兼容旧导入路径
"""
from common.L3_0_base import BaseModule

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
import numpy as np

# IWorldModel 统一重导出自 foundation（消除重复定义）
from common.L3_0_base.base.model.interface import IWorldModel
from common.L3_0_base.base.world.model import (
    IAlignmentComponent,
    ICognitiveComponent,
    IPerceptionComponent,
    IPhysicsComponent,
)

from .types import (
    WorldModelConfig,
    WorldModelState,
    WorldModelPrediction,
    WorldModelObservation,
    ModelPerformance,
)


__all__ = [
    'IWorldModel',
    'IPerceptionComponent',
    'IPhysicsComponent',
    'ICognitiveComponent',
    'IAlignmentComponent',
]
