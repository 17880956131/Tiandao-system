# -*- coding: utf-8 -*-
"""工具类型定义 — L1 定义层权威版本

此模块包含所有跨层共享的工具类型定义。
L2/L3/L4 层应从此处导入，避免循环依赖。
"""
from __future__ import annotations

from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set


class ToolCategory(Enum):
    """工具类别 — 权威定义（原为 L3 定义，2026-07-31 下沉至 L1）"""
    BROWSER = "browser"
    SCREEN = "screen"
    INPUT = "input"
    FILE = "file"
    NETWORK = "network"
    SYSTEM = "system"
    COGNITION = "cognition"
    GAME = "game"
    UTILITY = "utility"
    UNKNOWN = "unknown"
    COMMUNICATION = 'COMMUNICATION'
    EXECUTION = 'EXECUTION'
    KNOWLEDGE = 'KNOWLEDGE'
    MEMORY = 'MEMORY'
    PERCEPTION = 'PERCEPTION'


class ToolStatus(Enum):
    """工具状态 — 权威定义"""
    AVAILABLE = "available"
    BUSY = "busy"
    DISABLED = "disabled"
    ERROR = "error"


class ToolPermissionLevel(Enum):
    """工具权限等级"""
    READ_ONLY = auto()
    WORKSPACE = auto()
    FULL_ACCESS = auto()


@dataclass
class ToolParameter:
    """工具参数定义"""
    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None
    enum_values: Optional[List[Any]] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    pattern: Optional[str] = None

    def validate(self, value: Any) -> tuple:
        """验证参数值"""
        if value is None:
            if self.required:
                return False, f"参数 '{self.name}' 是必需的"
            return True, ""

        if self.enum_values and value not in self.enum_values:
            return False, f"参数 '{self.name}' 必须是 {self.enum_values} 之一"

        if self.type in ("number", "int", "float"):
            try:
                num_val = float(value)
                if self.min_value is not None and num_val < self.min_value:
                    return False, f"参数 '{self.name}' 必须 >= {self.min_value}"
                if self.max_value is not None and num_val > self.max_value:
                    return False, f"参数 '{self.name}' 必须 <= {self.max_value}"
            except (ValueError, TypeError):
                return False, f"参数 '{self.name}' 必须是数字"

        if self.type == "string" and self.pattern:
            import re
            if not re.match(self.pattern, str(value)):
                return False, f"参数 '{self.name}' 格式不正确"

        return True, ""


@dataclass
class ToolStats:
    """工具统计"""
    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    avg_execution_time_ms: float = 0.0
    success_rate: float = 0.0
    last_used: float = 0.0
    error_count_by_type: Dict[str, int] = field(default_factory=dict)
    total_time_ms: Any = None


@dataclass
class PermissionCheckResult:
    """权限检查结果"""
    allowed: bool = False
    reason: str = ""
    requires_approval: bool = False


__all__ = [
    "ToolCategory",
    "ToolStatus",
    "ToolPermissionLevel",
    "ToolParameter",
    "ToolStats",
    "PermissionCheckResult",
]