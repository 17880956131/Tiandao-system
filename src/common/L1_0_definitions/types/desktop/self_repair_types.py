# -*- coding: utf-8 -*-
"""Webwright 自修复扩展 — 类型定义（L1 定义层）

从 L4_0_engines.desktop.webwright.repair.extension 下沉的纯数据类型，包含：
  - SelfRepairResult: 自修复结果
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List


@dataclass
class SelfRepairResult:
    success: bool = False
    original_error: str = ""
    repair_attempts: int = 0
    final_action_idx: int = 0
    repaired_selector: str = ""
    candidates: List[Any] = field(default_factory=list)
    total_repair_ms: float = 0.0
