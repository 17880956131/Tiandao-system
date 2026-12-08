# -*- coding: utf-8 -*-
"""内置工具集 — 提供基础工具供模型调用

包含:
  - 计算器: 数学表达式计算
  - 时间查询: 获取当前时间
  - 天气查询: （占位，模拟实现）
  - 代码执行: （占位，安全沙箱版）
"""
from __future__ import annotations

import math
import time
import datetime
from typing import Any, Dict


def calculator(expression: str) -> Dict[str, Any]:
    """安全计算器 — 计算数学表达式

    Args:
        expression: 数学表达式字符串，如 "2 + 3 * 4"

    Returns:
        计算结果
    """
    safe_dict = {
        'abs': abs, 'round': round, 'min': min, 'max': max,
        'sqrt': math.sqrt, 'pow': math.pow, 'log': math.log,
        'log10': math.log10, 'sin': math.sin, 'cos': math.cos,
        'tan': math.tan, 'pi': math.pi, 'e': math.e,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, safe_dict)
        return {"expression": expression, "result": result, "success": True}
    except Exception as e:
        return {"expression": expression, "error": str(e), "success": False}


def get_current_time(timezone: str = "Asia/Shanghai") -> Dict[str, Any]:
    """获取当前时间

    Args:
        timezone: 时区（目前仅支持本地时间）

    Returns:
        当前时间信息
    """
    now = datetime.datetime.now()
    return {
        "timezone": timezone,
        "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp": time.time(),
        "weekday": now.strftime("%A"),
    }


def web_search(query: str, num_results: int = 5) -> Dict[str, Any]:
    """网页搜索（占位实现）

    Args:
        query: 搜索关键词
        num_results: 返回结果数量

    Returns:
        搜索结果列表
    """
    return {
        "query": query,
        "results": [
            {
                "title": f"关于 '{query}' 的搜索结果 {i+1}",
                "snippet": f"这是关于 '{query}' 的第 {i+1} 条结果摘要...",
                "url": f"https://example.com/result/{i+1}",
            }
            for i in range(num_results)
        ],
        "note": "占位实现，实际使用时需接入真实搜索 API",
    }


def register_builtin_tools(registry) -> None:
    """将所有内置工具注册到 ToolRegistry"""
    registry.register(
        name="calculator",
        func=calculator,
        description="安全的数学计算器，支持加减乘除、三角函数、对数等运算",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "数学表达式，如 '2 + 3 * 4'、'sqrt(16)' 等",
                }
            },
            "required": ["expression"],
        },
    )

    registry.register(
        name="get_current_time",
        func=get_current_time,
        description="获取当前日期和时间",
        parameters={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "时区，如 'Asia/Shanghai'",
                    "default": "Asia/Shanghai",
                }
            },
        },
    )

    registry.register(
        name="web_search",
        func=web_search,
        description="搜索网页信息（占位实现）",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词",
                },
                "num_results": {
                    "type": "integer",
                    "description": "返回结果数量",
                    "default": 5,
                }
            },
            "required": ["query"],
        },
    )


__all__ = [
    "calculator",
    "get_current_time",
    "web_search",
    "register_builtin_tools",
]
