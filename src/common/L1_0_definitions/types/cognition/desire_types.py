# -*- coding: utf-8 -*-
"""进化欲望检测类型定义 — L1 定义层版本"""
from __future__ import annotations
from enum import Enum


class DesireTriggerType(Enum):
    PERFORMANCE_PLATEAU = "performance_plateau"
    ENTROPY_STAGNATION = "entropy_stagnation"
    ERROR_SIGNATURE = "error_signature"
    USER_COMMAND = "user_command"
    KNOWLEDGE_GAP = "knowledge_gap"
    SCHEDULED_EVOLUTION = "scheduled_evolution"


__all__ = ["DesireTriggerType"]
