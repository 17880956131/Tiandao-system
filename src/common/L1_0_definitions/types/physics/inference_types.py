# -*- coding: utf-8 -*-
"""联合物理推断器类型定义 — L1 定义层版本

从 L4_0_engines.world.physics.joint.physical.inference 下沉的纯类型:
  ParamType (Enum)
  ParamSpec / InferredPhysicalParams (dataclass)

注: np.ndarray 字段在 L1 用 Any 替代以避免硬依赖 numpy。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ParamType(Enum):
    EXPLICIT = "explicit"
    IMPLICIT_DYNAMICS = "implicit_dynamics"
    CALIBRATION = "calibration"
    CATEGORY = 'CATEGORY'
    FLOAT = 'FLOAT'
    INT = 'INT'


# 域前缀别名 — 消除与 self_optimizing/hal_core_types 的命名歧义
PhysicsParamType = ParamType


@dataclass
class ParamSpec:
    """单个参数的规范"""
    name: str
    param_type: ParamType
    initial_value: float = 0.5
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    is_observable: bool = True
    description: str = ""


@dataclass
class InferredPhysicalParams:
    """联合推断结果 — 对标 EMMA 的输出"""
    explicit_params: Any           # np.ndarray
    implicit_dynamics: Any         # np.ndarray
    calibration_offsets: Any       # np.ndarray
    confidence: float = 0.0
    trajectory_loss: float = 0.0
    constraint_loss: float = 0.0
    total_loss: float = 0.0
    convergence_status: str = "unknown"
    n_iterations: int = 0
    param_history: List[Dict] = field(default_factory=list)


__all__ = [
    "ParamType",
    "ParamSpec",
    "InferredPhysicalParams",
]
