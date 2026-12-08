# -*- coding: utf-8 -*-
"""天道工具系统类型定义 — re-export 桥接
类型已下沉到 L1_0_definitions.types.tools.tool_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.tools.tool_types import (
    ToolPermissionLevel,
    PermissionCheckResult,
)
# [修复 2026-08-17 代码内部死引用专项] ToolSpec 未随类型下沉至 L1，改为从实际定义位置导入
from common.L4_0_engines.research.claw.tool._types import ToolSpec

PermissionLevel = ToolPermissionLevel

__all__ = [
    "PermissionLevel",
    "ToolPermissionLevel",
    "ToolSpec",
    "PermissionCheckResult",
]
