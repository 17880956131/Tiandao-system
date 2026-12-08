# -*- coding: utf-8 -*-
"""递归安全守护 — 类型定义（L1 定义层）

从 L4_0_engines.safety.recursive.safety.guard 下沉的纯数据类型，包含：
  - GuardState: 守护状态枚举
  - GuardCheckResult: 守护检查结果
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict


class GuardState(Enum):
    NORMAL = "normal"
    DEPTH_WARNING = "depth_warning"
    DEPTH_CRITICAL = "depth_critical"
    FROZEN = "frozen"
    AUDIT_REQUIRED = "audit_required"
    SHUTDOWN = "shutdown"


@dataclass
class GuardCheckResult:
    allowed: bool
    reason: str
    state: GuardState
    axiom_results: Dict[str, bool]
    integrity_valid: bool
    depth_info: Dict[str, int]
    cooldown_remaining_s: float
    requires_human: bool
    audit_snapshot: Dict[str, Any]
