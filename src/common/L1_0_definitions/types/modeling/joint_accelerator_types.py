# -*- coding: utf-8 -*-
"""联合加速器 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.optimization.joint_accelerator 下沉的纯数据类型，包含：
  - BranchHint: 分支提示
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BranchHint:
    predicted_state: int
    confidence: float
