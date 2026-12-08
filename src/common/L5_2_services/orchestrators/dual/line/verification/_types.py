# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class DualLineStepMetrics:
    step: int = 0
    line1_dataset_score: float = 0.0
    line2_physical_score: float = 0.0
    line2_web_score: float = 0.0
    cross_consistency: float = 0.0
    triple_line_result: Dict[str, Any] = field(default_factory=dict)
    loss: float = 1.0
    dataset_categories: List[str] = field(default_factory=list)
    web_queries_made: int = 0
    sensory_source: str = "synthetic"
    timestamp: str = ""


@dataclass
class DualLineReport:
    total_steps: int = 0
    avg_cross_consistency: float = 0.0
    best_cross_consistency: float = 0.0
    avg_loss: float = 0.0
    web_queries_total: int = 0
    triple_checks_passed: int = 0
    triple_checks_total: int = 0
    start_time: str = ""
    end_time: str = ""
    steps: List[DualLineStepMetrics] = field(default_factory=list)
