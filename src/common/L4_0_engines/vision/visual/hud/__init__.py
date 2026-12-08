# -*- coding: utf-8 -*-
"""HUD 仪表盘子模块

包含:
  - avatar_overlay.py — 虚拟形象叠加层 (AvatarOverlay)
  - cognition.py      — 认知矩阵可视化器 (CognitionMatrixVisualizer)
  - system.py         — 系统 HUD 仪表盘 (SystemDashboard)
"""
from .avatar_overlay import AvatarOverlay
from .cognition import CognitionMatrixVisualizer
from .system import SystemDashboard

__all__ = [
    "AvatarOverlay",
    "CognitionMatrixVisualizer",
    "SystemDashboard",
]
