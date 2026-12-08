# -*- coding: utf-8 -*-
"""
时空对齐组件 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.world.spacetime.aligner。
本文件保留兼容入口（L4 版本已含 BaseModule，L5 直接重导出）。

整改记录：
  - 原实现与 common 版本 70.5% 重复（L5 为 L4 的子集，仅含 3/4 个类）
  - 2026-07-09 改为薄壳重导出
"""
from __future__ import annotations

from common.L4_0_engines.world.spacetime.aligner import (
    KalmanTracker,
    AudioToRPMConverter,
    ChartCurveExtractor,
)

__all__ = [
    "KalmanTracker",
    "AudioToRPMConverter",
    "ChartCurveExtractor",
]
