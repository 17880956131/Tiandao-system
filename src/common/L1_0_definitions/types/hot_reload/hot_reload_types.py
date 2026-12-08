# -*- coding: utf-8 -*-
"""热重载类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HotReloadEvent:
    event_type: str = ""
    module_name: str = ""
    timestamp: float = 0.0


@dataclass
class HotReloadConfig:
    enabled: bool = True
    watch_paths: list = None
    exclude_patterns: list = None


@dataclass
class ReloadStatus:
    status: str = "idle"
    last_reload_at: float = 0.0
    success_count: int = 0
    error_count: int = 0


__all__ = [
    "HotReloadEvent",
    "HotReloadConfig",
    "ReloadStatus",
]
