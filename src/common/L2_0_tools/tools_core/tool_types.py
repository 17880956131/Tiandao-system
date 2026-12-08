# -*- coding: utf-8 -*-
"""
工具类型定义模块 — L2 工具层

包含：工具元数据、执行记录等 L2 层特有类型。
跨层共享类型（ToolCategory, ToolStatus, ToolParameter, ToolStats）从 L1 导入。
"""

from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field
from enum import Enum

from common.L1_0_definitions.types.tools.tool_types import (
    ToolCategory,
    ToolStatus,
    ToolParameter,
    ToolStats,
)


def _lazy_tool_capability():
    """L4 能力类型懒加载（打破 L2↔L4 循环依赖）"""
    try:
        from common.L4_0_engines.infra.stc.tool._types import ToolCapability
        return ToolCapability
    except ImportError:
        from enum import Enum as _Enum
        class ToolCapability(_Enum):
            DEFAULT = "default"
        return ToolCapability


@dataclass
class ToolMetadata:
    """工具元数据"""
    name: str
    description: str
    category: ToolCategory = ToolCategory.UNKNOWN
    version: str = "1.0.0"
    parameters: List[ToolParameter] = field(default_factory=list)
    return_type: str = "any"
    capabilities: Set[Any] = field(default_factory=set)
    examples: List[Dict[str, Any]] = field(default_factory=list)
    author: str = ""
    tags: List[str] = field(default_factory=list)
    deprecation_warning: Optional[str] = None
    experimental: bool = False


@dataclass
class ToolExecution:
    """工具执行记录"""
    execution_id: str
    tool_name: str
    arguments: Dict[str, Any]
    start_time: float
    end_time: Optional[float] = None
    success: bool = False
    result: Any = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    user_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


__all__ = [
    "ToolCategory",
    "ToolStatus",
    "ToolParameter",
    "ToolStats",
    "ToolMetadata",
    "ToolExecution",
    "_lazy_tool_capability",
]