# -*- coding: utf-8 -*-
"""HUD 仪表盘类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class HUDLayout(Enum):
    EXPANDED = "expanded"
    COMPACT = "compact"
    MINIMAL = "minimal"


class HUDSeverity(Enum):
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class HUDBarSegment:
    filled: int = 0
    total: int = 100
    label: str = ""
    severity: str = "normal"


@dataclass
class HUDLine:
    text: str = ""
    severity: str = "normal"
    icon: str = ""
    visible: bool = True


@dataclass
class HUDState:
    model_name: str = "Tiandao"
    session_name: str = ""
    session_duration_s: float = 0.0
    cognition_pct: float = 0.0
    cognition_bar: HUDBarSegment = field(default_factory=HUDBarSegment)
    drift: float = 0.0
    entropy: float = 0.0
    energy: float = 0.0


__all__ = ["HUDLayout", "HUDSeverity", "HUDBarSegment", "HUDLine", "HUDState"]
