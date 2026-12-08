# -*- coding: utf-8 -*-
"""PDE 引擎 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.engine.pde 下沉的纯数据类型，包含：
  - PDEConfig: PDE 配置
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple


@dataclass
class PDEConfig:
    pde_type: Any = None
    grid_size: Tuple[int, int] = (64, 64)
    dx: float = 1.0
    dt: float = 0.01
