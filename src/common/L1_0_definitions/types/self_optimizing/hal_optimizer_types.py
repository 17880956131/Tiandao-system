# -*- coding: utf-8 -*-
"""HAL 优化器共享数据类型 — 从 L5_2_services/self_optimizing/hal_optimizer.py 下沉"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


@dataclass
class GAGeneration:
    """遗传算法代际记录"""
    generation: int
    best_fitness: float
    best_individual: Dict[str, Any]
    avg_fitness: float
    population: List[Tuple[float, Dict[str, Any]]]
    elapsed_s: float


__all__ = ["GAGeneration"]
