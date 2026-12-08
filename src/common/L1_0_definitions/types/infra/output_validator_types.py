# -*- coding: utf-8 -*-
"""输出验证器 — 类型定义（L1 定义层）

从 L4_0_engines.infra.validation.output_validator 下沉的纯数据类型，包含：
  - OutputCheckResult: 输出检查结果
  - NeuralCircuitCheck: 神经回路检查结果
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class OutputCheckResult:
    passed: bool
    fact_ok: bool
    physics_ok: bool
    state_match: bool
    fact_reason: str = ""
    physics_reason: str = ""
    state_reason: str = ""
    overall_confidence: float = 0.0
    correction: str = ""
    checks_detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NeuralCircuitCheck:
    matched: bool
    active_entity: str
    output_entity: str
    status: str
    drift_detected: bool
    corrected_output: str = ""
