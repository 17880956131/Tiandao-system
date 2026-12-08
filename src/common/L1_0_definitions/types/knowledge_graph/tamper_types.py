# -*- coding: utf-8 -*-
"""知识图谱防篡改类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class TamperSeverity(Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    CLEAN = 'CLEAN'
    SUSPICIOUS = 'SUSPICIOUS'
    TAMPERED = 'TAMPERED'


class DefenseAction(Enum):
    NONE = "none"
    LOG_ONLY = "log_only"
    ALERT = "alert"
    AUTO_RESTORE = "auto_restore"
    READONLY_MODE = "readonly_mode"
    LOCKDOWN = "lockdown"


@dataclass
class TamperReport:
    report_id: str
    severity: TamperSeverity = TamperSeverity.NONE
    action_taken: DefenseAction = DefenseAction.NONE
    message: str = ""
    detected_at: float = 0.0
    anomalies: List[Dict[str, Any]] = field(default_factory=list)
    restored_from_slice: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)


__all__ = ["TamperSeverity", "DefenseAction", "TamperReport"]
