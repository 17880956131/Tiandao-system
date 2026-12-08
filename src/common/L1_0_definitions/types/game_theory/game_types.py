# -*- coding: utf-8 -*-
"""游戏理论类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class GameModel:
    """博弈模型数据结构"""
    name: str
    category: str
    players: int
    strategies: List[str]
    payoff_matrix: Dict[Tuple, List[float]]
    nash_equilibria: List[Tuple]
    description: str = ""


__all__ = ["GameModel"]
