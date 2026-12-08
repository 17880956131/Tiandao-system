# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class RSIReport:
    """RSI 一次完整运行报告"""
    timestamp: str = ""
    config_path: str = ""
    populations_size: int = 0
    generations: int = 0
    original_modules: int = 0
    best_score: float = 0.0
    best_modules: int = 0
    best_config_path: str = ""
    total_sandbox_checks: int = 0
    total_elapsed_s: float = 0.0
    generational_data: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "config_path": self.config_path,
            "population_size": self.populations_size,
            "generations": self.generations,
            "original_modules": self.original_modules,
            "best_score": round(self.best_score, 4),
            "best_modules": self.best_modules,
            "best_config_path": self.best_config_path,
            "total_sandbox_checks": self.total_sandbox_checks,
            "total_elapsed_s": round(self.total_elapsed_s, 1),
            "generational_data": self.generational_data,
        }

    def save(self, path: str = None):
        path = path or str(PROJECT_ROOT / "data/exports/rsi_report.json")
        if not os.path.isabs(path):
            path = str(PROJECT_ROOT / path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
