# -*- coding: utf-8 -*-
"""绘画收敛监控 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.painting.convergence.monitor 下沉的纯数据类型，包含：
  - ConvergenceState: 收敛状态枚举
"""
from __future__ import annotations

from enum import Enum


class ConvergenceState(Enum):
    IDLE = "idle"
    MONITORING = "monitoring"
    CONVERGING = "converging"
    CONVERGED = "converged"
    STUCK = "stuck_alert"
    USER_OVERRIDE = "user_override"
    MAXED_OUT = "maxed_out"
    DONE = "confirmed_done"
