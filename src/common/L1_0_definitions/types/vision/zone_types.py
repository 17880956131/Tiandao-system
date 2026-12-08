# -*- coding: utf-8 -*-
"""多边形区域门控类型定义 — L1 定义层版本"""
from __future__ import annotations
from enum import Enum


class ZoneEventType(Enum):
    ENTER = "enter"
    LEAVE = "leave"
    DWELL = "dwell"
    CROSS = "cross"
    COUNT = "count"


class AttentionMode(Enum):
    FOCUSED = "focused"
    SCANNING = "scanning"
    ALERT = "alert"
    IDLE = "idle"


__all__ = ["ZoneEventType", "AttentionMode"]
