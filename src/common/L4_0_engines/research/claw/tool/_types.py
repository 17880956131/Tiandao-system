# -*- coding: utf-8 -*-
"""Claw-Code 工具系统 — 类型定义

从 system.py 提取的纯类型（Enum + dataclass），与引擎类分离。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, Optional


from common.L1_0_definitions.types.permissions.level_types import PermissionLevel


@dataclass
class PermissionCheck:
    allowed: bool
    level: PermissionLevel
    reason: str = ""
    requires_approval: bool = False


@dataclass
class ToolSpec:
    name: str
    description: str
    permission: PermissionLevel
    parameters: Dict[str, Any] = field(default_factory=dict)
    handler: Optional[Callable] = None
    category: str = "general"
    timeout_ms: int = 30000
    is_async: bool = False
    version: str = "1.0"
    enabled: 'Any' = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "permission": self.permission.name,
            "category": self.category,
            "parameters": self.parameters,
        }
