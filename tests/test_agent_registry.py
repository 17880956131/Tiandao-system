"""工具注册表测试"""
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from common.L2_0_tools.agent.tool.registry import (
    AgentToolRegistry, ToolDef, CommandDef,
)


class TestToolRegistration:
    """注册工具 + 验证计数"""

    def test_register_single_tool(self):
        registry = AgentToolRegistry()
        tool = ToolDef(
            name="test_echo",
            toolset="test",
            description="Echo test tool",
        )
        registry.register(tool)
        assert len(registry._tools) == 1
        assert registry.get("test_echo") is tool

    def test_register_multiple_tools(self):
        registry = AgentToolRegistry()
        for i in range(5):
            tool = ToolDef(
                name=f"tool_{i}",
                toolset="batch",
                description=f"Tool {i}",
            )
            registry.register(tool)
        assert len(registry._tools) == 5

    def test_register_many(self):
        registry = AgentToolRegistry()
        tools = [
            ToolDef(name=f"m_{i}", toolset="many", description="")
            for i in range(3)
        ]
        registry.register_many(tools)
        assert len(registry._tools) == 3

    def test_unregister(self):
        registry = AgentToolRegistry()
        tool = ToolDef(name="tmp", toolset="test", description="")
        registry.register(tool)
        assert registry.unregister("tmp") is True
        assert len(registry._tools) == 0
        assert registry.unregister("nonexistent") is False


class TestCommandRegistry:
    """注册命令 + 别名解析"""

    def test_register_command(self):
        registry = AgentToolRegistry()
        cmd = CommandDef(name="ping", description="Ping check")
        registry.register_command(cmd)
        assert registry.resolve_command("ping") is cmd

    def test_alias_resolution(self):
        registry = AgentToolRegistry()
        cmd = CommandDef(
            name="status",
            description="Show status",
            aliases=("st", "stat"),
        )
        registry.register_command(cmd)
        assert registry.resolve_command("status") is cmd
        assert registry.resolve_command("st") is cmd
        assert registry.resolve_command("stat") is cmd

    def test_alias_not_override_existing(self):
        """别名不应覆盖已注册的同名命令"""
        registry = AgentToolRegistry()
        cmd_a = CommandDef(name="cmd_a", description="A", aliases=("x",))
        cmd_b = CommandDef(name="x", description="B")
        registry.register_command(cmd_a)
        registry.register_command(cmd_b)
        assert registry.resolve_command("x") is cmd_b


class TestCommandDispatch:
    """命令调度"""

    def test_dispatch_with_args(self):
        registry = AgentToolRegistry()
        cmd = CommandDef(
            name="greet",
            description="Greet user",
            handler=lambda args: f"Hello, {args}!",
        )
        registry.register_command(cmd)
        result = registry.dispatch_command("greet", "World")
        assert result == "Hello, World!"

    def test_dispatch_unknown_command(self):
        registry = AgentToolRegistry()
        result = registry.dispatch_command("nonexistent")
        assert "未知命令" in result

    def test_dispatch_no_handler(self):
        registry = AgentToolRegistry()
        cmd = CommandDef(name="noop", description="No handler")
        registry.register_command(cmd)
        result = registry.dispatch_command("noop")
        assert "无处理器" in result
