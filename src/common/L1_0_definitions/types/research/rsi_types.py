# -*- coding: utf-8 -*-
"""RSI 时间预算 — 类型定义（L1 定义层）

从 L4_0_engines.research.rsi.time.budgeted.rsi 下沉的纯数据类型，包含：
  - TimeBudgetConfig: 时间预算配置
  - TimeBudgetResult: 时间预算实验结果
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TimeBudgetConfig:
    budget_minutes: float = 5.0
    population_per_gen: int = 8
    max_generations: int = 100
    sandbox_validate: bool = True
    export_dir: str = "data/exports/experiments/"
    early_stop_stagnation: int = 10


@dataclass
class TimeBudgetResult:
    budget_minutes: float
    experiments_completed: int
    best_unified_score: float
    best_modules_before: int
    best_modules_after: int
    kept_count: int
    discarded_count: int
    elapsed_s: float
    best_config_path: str = ""
    progress_over_time: List[Dict] = field(default_factory=list)
