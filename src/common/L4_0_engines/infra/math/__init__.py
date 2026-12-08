# -*- coding: utf-8 -*-
"""
数学基础引擎 — 统一导出

包含:
  - GlobalLyapunovPotential: 全局 Lyapunov 函数（收敛保证）
  - EnergyHomeostasis: 能量稳态维持（势垒保护）
  - ChaosEdgeController: 混沌边缘控制器（分岔检测）
  - AwakeningCriteria: 开智判据（相变条件检测）
  - TiandaoMathematicalFoundation: 数学基础总控
"""

from .foundation import (
    GlobalLyapunovPotential,
    EnergyHomeostasis,
    ChaosEdgeController,
    AwakeningCriteria,
    TiandaoMathematicalFoundation,
)

__all__ = [
    "GlobalLyapunovPotential",
    "EnergyHomeostasis",
    "ChaosEdgeController",
    "AwakeningCriteria",
    "TiandaoMathematicalFoundation",
]