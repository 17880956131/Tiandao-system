# -*- coding: utf-8 -*-
"""统一 Agent 工具注册表 + Skill 系统 - Unified Agent Tool Registry

参考 hermes-agent 的工具注册模式:
  - 集中式工具注册表（schema + handler + 可用性检查）
  - 工具集 (toolset) 分组管理
  - 环境依赖检测
  - 多平台同步命令定义
  - Skill 自动发现与加载

与天道现有 Agent 子系统集成:
  - SpatialClaw → spatial 工具集
  - Godel Agent → introspection 工具集
  - Manus → execution 工具集
  - Webwright → browser 工具集
  - Dream Cycle → dream 工具集
"""

from __future__ import annotations

import os
import importlib.util
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum

from common.L2_0_tools.tools_core.tool_base import ToolBase


from common.L3_0_base.base.tool.tool_registry import ToolCategory


import logging
_logger = logging.getLogger(__name__)
@dataclass
class ToolDef:
    name: str
    toolset: str
    description: str
    schema: Dict[str, Any] = field(default_factory=dict)
    handler: Optional[Callable] = None
    check_fn: Optional[Callable[[], bool]] = None
    requires_env: List[str] = field(default_factory=list)
    category: ToolCategory = ToolCategory.COGNITION
    enabled: bool = True
    timeout_sec: float = 30.0


@dataclass
class CommandDef:
    name: str
    description: str
    category: str = "General"
    aliases: tuple = ()
    args_hint: str = ""
    handler: Optional[Callable] = None


class L2AgentToolRegistry(ToolBase):
    """统一 Agent 工具注册表 + Skill 系统

    所有 Agent 子系统的工具统一管理，支持:
      - 工具注册/注销/可用性检查
      - 工具集分组
      - 命令定义与别名
      - Skill 目录自动发现
      - 命令调度与帮助文本生成
    """

    def __init__(self):
        super().__init__()
        self._tools: Dict[str, ToolDef] = {}
        self._toolsets: Dict[str, List[str]] = {}
        self._commands: Dict[str, CommandDef] = {}

    def register(self, tool: ToolDef):
        self._tools[tool.name] = tool
        if tool.toolset not in self._toolsets:
            self._toolsets[tool.toolset] = []
        if tool.name not in self._toolsets[tool.toolset]:
            self._toolsets[tool.toolset].append(tool.name)
        # ── 同步到统一注册中心 ──
        try:
            from common.L3_0_base.base.registry.central_registry import get_central_registry
            get_central_registry().register_tool(tool)
        except Exception as e:
            _logger.debug("register 操作失败: %s", e)

    def register_many(self, tools: List[ToolDef]):
        for t in tools:
            self.register(t)

    def unregister(self, name: str) -> bool:
        if name in self._tools:
            tool = self._tools.pop(name)
            if tool.toolset in self._toolsets:
                self._toolsets[tool.toolset] = [
                    t for t in self._toolsets[tool.toolset] if t != name]
            return True
        return False

    def get(self, name: str) -> Optional[ToolDef]:
        return self._tools.get(name)

    def check_available(self, name: str) -> bool:
        tool = self._tools.get(name)
        if tool is None or not tool.enabled:
            return False
        if tool.check_fn is not None:
            try:
                return tool.check_fn()
            except Exception:
                return False
        for env_var in tool.requires_env:
            if not os.getenv(env_var):
                return False
        return True

    def list_tools(self, toolset: str = None,
                   category: ToolCategory = None) -> List[ToolDef]:
        tools = list(self._tools.values())
        if toolset is not None:
            names = self._toolsets.get(toolset, [])
            tools = [t for t in tools if t.name in names]
        if category is not None:
            tools = [t for t in tools if t.category == category]
        return tools

    def list_available(self, toolset: str = None,
                       category: ToolCategory = None) -> List[ToolDef]:
        return [t for t in self.list_tools(toolset, category)
                if self.check_available(t.name)]

    def get_tool_schemas(self, toolset: str = None) -> List[Dict[str, Any]]:
        schemas = []
        for tool in self.list_available(toolset):
            schema = dict(tool.schema)
            schema.setdefault("name", tool.name)
            schema.setdefault("description", tool.description)
            schemas.append(schema)
        return schemas

    def call_tool(self, name: str, args: Dict[str, Any] = None) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"Tool not found: {name}")
        if not self.check_available(name):
            raise RuntimeError(f"Tool unavailable: {name}")
        if tool.handler is None:
            raise ValueError(f"Tool has no handler: {name}")
        return tool.handler(args or {})

    def get_toolsets(self) -> List[str]:
        return list(self._toolsets.keys())

    def register_command(self, cmd: CommandDef):
        self._commands[cmd.name] = cmd
        for alias in cmd.aliases:
            if alias not in self._commands:
                self._commands[alias] = cmd

    def get_command(self, name: str) -> Optional[CommandDef]:
        return self._commands.get(name)

    def list_commands(self, category: str = None) -> List[CommandDef]:
        cmds = list(self._commands.values())
        if category:
            cmds = [c for c in cmds if c.category == category]
        seen = set()
        unique = []
        for c in cmds:
            if c.name not in seen:
                seen.add(c.name)
                unique.append(c)
        return unique

    def resolve_command(self, name: str) -> Optional[CommandDef]:
        return self._commands.get(name)

    def dispatch_command(self, name: str, args: str = "") -> str:
        cmd = self.resolve_command(name)
        if cmd is None:
            return f"未知命令: {name}"
        if cmd.handler is None:
            return f"命令 {name} 无处理器"
        try:
            return str(cmd.handler(args))
        except Exception as e:
            return f"命令 {name} 执行失败: {e}"

    def format_command_list(self) -> str:
        by_cat: Dict[str, list] = {}
        for cmd in self.list_commands():
            if cmd.category not in by_cat:
                by_cat[cmd.category] = []
            by_cat[cmd.category].append(cmd)

        lines = []
        for cat, cmds in sorted(by_cat.items()):
            lines.append(f"\n[{cat}]")
            seen = set()
            for cmd in cmds:
                if cmd.name in seen:
                    continue
                seen.add(cmd.name)
                aliases_txt = f" ({', '.join(cmd.aliases)})" if cmd.aliases else ""
                hints = f" {cmd.args_hint}" if cmd.args_hint else ""
                lines.append(f"  /{cmd.name}{aliases_txt}{hints} — {cmd.description}")
        return "\n".join(lines)

    def discover_skills(self, skills_dir: str) -> int:
        if not os.path.isdir(skills_dir):
            return 0

        loaded = 0
        for entry in sorted(os.listdir(skills_dir)):
            skill_path = os.path.join(skills_dir, entry)
            if not os.path.isdir(skill_path):
                continue

            init_file = os.path.join(skill_path, "__init__.py")
            skill_file = os.path.join(skill_path, "skill.py")
            target = (
                init_file if os.path.exists(init_file)
                else skill_file if os.path.exists(skill_file)
                else None
            )
            if target is None:
                continue

            try:
                spec = importlib.util.spec_from_file_location(
                    f"tiandao_skill_{entry}", target)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

                if hasattr(mod, 'TOOLS'):
                    for tool in mod.TOOLS:
                        if not tool.toolset:
                            tool.toolset = entry
                        self.register(tool)

                if hasattr(mod, 'COMMANDS'):
                    for cmd in mod.COMMANDS:
                        self.register_command(cmd)

                loaded += 1
            except Exception as e:
                _logger.debug("discover_skills 操作失败: %s", e)

        return loaded

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_tools": len(self._tools),
            "available_tools": len(self.list_available()),
            "toolsets": len(self._toolsets),
            "commands": len(self.list_commands()),
        }


# [Phase 6.5 P3 T9] 别名兼容：测试和旧代码导入 AgentToolRegistry
# 实际类名为 L2AgentToolRegistry，此处提供别名保持向后兼容
AgentToolRegistry = L2AgentToolRegistry
