# -*- coding: utf-8 -*-
"""
工具工厂模块

包含：ToolFactory（创建预置工具的静态工厂方法）
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import time

from .tool_types import ToolCategory, ToolParameter
from .function_tool import FunctionTool


class ToolFactory(ToolBase):
    @staticmethod
    def create_echo_tool() -> FunctionTool:
        return FunctionTool(
            name="echo", description="回显输入内容",
            func=lambda text: text, category=ToolCategory.UTILITY,
            parameters=[ToolParameter(
                name="text", type="string", description="要回显的文本")])

    @staticmethod
    def create_delay_tool() -> FunctionTool:
        return FunctionTool(
            name="delay", description="延时执行",
            func=lambda seconds: time.sleep(float(seconds)),
            category=ToolCategory.UTILITY,
            parameters=[ToolParameter(
                name="seconds", type="number", description="延时秒数",
                min_value=0.1, max_value=60)])

    @staticmethod
    def create_math_tool(operation: str) -> FunctionTool:
        operations = {
            'add': lambda a, b: a + b,
            'subtract': lambda a, b: a - b,
            'multiply': lambda a, b: a * b,
            'divide': lambda a, b: a / b if b != 0
            else "Error: Division by zero"
        }
        func = operations.get(operation, lambda a, b: "Unknown operation")
        descriptions = {
            'add': '加法运算', 'subtract': '减法运算',
            'multiply': '乘法运算', 'divide': '除法运算'
        }
        return FunctionTool(
            name=f"math_{operation}",
            description=descriptions.get(operation, '数学运算'),
            func=func, category=ToolCategory.UTILITY,
            parameters=[
                ToolParameter(name="a", type="number", description="操作数A"),
                ToolParameter(name="b", type="number", description="操作数B")])
