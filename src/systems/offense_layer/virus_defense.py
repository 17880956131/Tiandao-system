# -*- coding: utf-8 -*-
"""
天矛安全防御模块 — 薄壳重导出

正本: common/L4_0_engines/safety/security/ai/virus/defense.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 97.1% 重复 L4 版本，改为重导出
"""
from common.L4_0_engines.safety.security.ai.virus.defense import (
    CognitiveAnomaly,
    CognitiveAnomalyDetector,
    AIVirusDefenseOrchestrator,
)

__all__ = [
    "CognitiveAnomaly",
    "CognitiveAnomalyDetector",
    "AIVirusDefenseOrchestrator",
]
