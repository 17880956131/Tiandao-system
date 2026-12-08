# -*- coding: utf-8 -*-
"""薄壳重导出: claw_tool_system
从 L5_2_services.claw_tool 重导出，保持 L5_0_core 导入路径兼容。
"""
from common.L5_2_services.claw_tool import (
    ToolSpec,
    ToolRegistry,
    PermissionLevel,
    get_default_registry,
)
from common.L4_0_engines.research.claw.tool.system import AgentOrchestrator

__all__ = [
    "ToolSpec",
    "ToolRegistry",
    "PermissionLevel",
    "get_default_registry",
    "AgentOrchestrator",
]
