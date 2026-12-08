# -*- coding: utf-8 -*-
"""连续物理场世界模型 — 类型定义（L1 定义层）

从 L4_1_models.world_model.pe.field.world.model 下沉的纯数据类型，包含：
  - ContinuousFieldConfig: 连续物理场配置
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class ContinuousFieldConfig:
    equation: str = "heat"
    spatial_dims: int = 2
    domain_range: Tuple[float, float] = (0.0, 1.0)
    time_range: Tuple[float, float] = (0.0, 1.0)
    grid_size: int = 64
    n_collocation: int = 1000
    pde_weight: float = 1.0
    bc_weight: float = 0.5
    ic_weight: float = 1.0
    gradient_check: bool = True
