# -*- coding: utf-8 -*-
"""
游戏理论核心求解器 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.evolution.game_theory.game.theory.integrator。
本文件保留兼容入口（L4 版本已含 BaseModule，L5 直接重导出）。
GameModel 从本地 types.py 重导出，GameTheoryBase 从本地 base.py 重导出。

整改记录：
  - 原实现与 common 版本 97.7% 重复（拆分为 base/types/core 三文件但逻辑一致）
  - 2026-07-09 改为薄壳重导出
"""
from __future__ import annotations

from .base import GameTheoryBase
from .types import GameModel
from common.L4_0_engines.evolution.game_theory.game.theory.integrator import (
    GameTheoryIntegrator,
)

__all__ = [
    "GameTheoryBase",
    "GameModel",
    "GameTheoryIntegrator",
]
