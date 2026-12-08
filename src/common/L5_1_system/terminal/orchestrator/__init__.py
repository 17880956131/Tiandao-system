# -*- coding: utf-8 -*-
"""终端编排器 — 参考 Scritty 设计

统一入口管理：
  - Terminal Panel: 快捷键操作入口
  - MCP Server: 协议服务接口
  - CLI: 命令行接口
"""

from .terminal_orchestrator import (
    ActionRoute,
    InterfaceType,
    TerminalOrchestrator,
)

__all__ = [
    "ActionRoute",
    "InterfaceType",
    "TerminalOrchestrator",
]