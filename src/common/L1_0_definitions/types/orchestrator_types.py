# -*- coding: utf-8 -*-
"""系统编排器类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class OrchestratorReport:
    """(P37 审计：项目共61个Orchestrator类。OrchestratorReport(L1)是编排器报告数据类，定义phase/status/elapsed_s/details等编排阶段报告字段。与L5中的OrchestratorReport为重复定义，建议以L1版本为权威。)"""
    phase: str = ""
    status: str = "pending"
    elapsed_s: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


__all__ = ["OrchestratorReport"]
