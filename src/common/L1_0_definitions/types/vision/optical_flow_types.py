# -*- coding: utf-8 -*-
"""光流计算类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Literal


class OpticalFlowAlgorithm(Enum):
    RAFT = "raft"
    FARNEBACK = "farneback"
    LUCASKANADE = "lk"


class OpticalFlowRepresentation(Enum):
    VECTOR_FIELD = "vector"
    MAGNITUDE_ANGLE = "polar"
    SCALAR_FIELD = "scalar"
    COMPONENT_WISE = "components"


@dataclass
class OpticalFlowConfig:
    algorithm: OpticalFlowAlgorithm = OpticalFlowAlgorithm.FARNEBACK
    representation: OpticalFlowRepresentation = OpticalFlowRepresentation.VECTOR_FIELD
    preferred_device: Literal["gpu", "npu", "cpu"] = "gpu"
    fallback_devices: list = None
    num_iterations: int = 20
    window_size: int = 15
    poly_n: int = 5
    output_scale: float = 1.0
    smooth_sigma: float = 1.0
    init_timeout: float = 5.0
    lazy_init: bool = True


__all__ = [
    "OpticalFlowAlgorithm", "OpticalFlowRepresentation", "OpticalFlowConfig",
]
