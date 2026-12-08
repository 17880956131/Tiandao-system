# -*- coding: utf-8 -*-
"""
工具注册中心基类 - 所有工具注册中心的基类

提供统一的工具注册、查找、执行接口。
所有工具注册相关模块都应继承或使用此类。

统一真相源：foundation.L3_0_base.tool_registry.BaseToolRegistry
历史迁移：原 foundation.L2_0_tools.tools_core.registry_core.ToolRegistry 已删除（2026-06-26），L2→L3 违规消除
重复实现（待治理）：
  - tiandao.L4_0_engines.research.claw.claw_tool_system.ToolRegistry（带权限管道）
  - tiandao.L4_0_engines.infra.stc_tool_registry.ToolRegistry（按领域索引）
  - tiandao.L4_1_models.cognitive.agent_core.ToolRegistry（带速率限制）
"""

import time
import logging
import threading
from typing import Dict, Any, List, Optional, Callable
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum

from ..module.module import BaseModule
from ..registry.central_registry import central_registry

# P1-2 fix: ToolCategory 下沉至 L1，消除 L2↔L3 循环导入
from common.L1_0_definitions.types.tools.tool_types import (
    ToolCategory,
    ToolStatus,
    ToolParameter,
    ToolStats,
)

from common.L2_0_tools.tools_core.tool_types import ToolMetadata

from common.L2_0_tools.tools_core.tool_base import BaseTool


from common.L2_0_tools.tools_core.function_tool import FunctionTool


class BaseToolRegistry(BaseModule):
    """工具注册中心基类

    提供统一的工具注册、查找、执行接口：
    - 线程安全的工具注册/注销
    - 按类别/标签/关键词搜索
    - 工具执行与统计
    - 推荐系统

    用法:
        registry = BaseToolRegistry()
        registry.register(FunctionTool(...))
        result = registry.execute("tool_name", param1=value1)
    """

    def __init__(self, name: str = "ToolRegistry", config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._tools: Dict[str, BaseTool] = {}
        self._categories: Dict[ToolCategory, List[str]] = defaultdict(list)
        self._tags: Dict[str, List[str]] = defaultdict(list)
        self._lock = threading.RLock()

    def _initialize(self):
        """初始化 - 注册内建工具"""
        self._register_builtin_tools()

    def _register_builtin_tools(self):
        """注册内建工具 - 子类可重写"""
        self.register(FunctionTool(
            name="echo",
            description="回显输入内容",
            func=lambda text: text,
            category=ToolCategory.UTILITY,
            parameters=[ToolParameter(
                name="text", type="string", description="要回显的文本")],
        ))
        self.register(FunctionTool(
            name="delay",
            description="延时执行",
            func=lambda seconds: time.sleep(float(seconds)),
            category=ToolCategory.UTILITY,
            parameters=[ToolParameter(
                name="seconds", type="number", description="延时秒数",
                min_value=0.1, max_value=60)],
        ))

    def register(self, tool: BaseTool) -> bool:
        """注册工具

        Args:
            tool: 工具实例

        Returns:
            是否注册成功
        """
        with self._lock:
            name = tool.metadata.name
            if name in self._tools:
                self.logger.warning("工具已存在，覆盖注册: %s", name)
                self.unregister(name)
            self._tools[name] = tool
            self._categories[tool.metadata.category].append(name)
            for tag in tool.metadata.tags:
                self._tags[tag].append(name)
            self.logger.info("注册工具: %s (%s)", name, tool.metadata.category.value)

            central_registry.register_tool(tool)

            return True

    def unregister(self, tool_name: str) -> bool:
        """注销工具

        Args:
            tool_name: 工具名称

        Returns:
            是否注销成功
        """
        with self._lock:
            if tool_name not in self._tools:
                return False
            tool = self._tools.pop(tool_name)
            cat = tool.metadata.category
            if tool_name in self._categories.get(cat, []):
                self._categories[cat].remove(tool_name)
            for tag in tool.metadata.tags:
                if tool_name in self._tags.get(tag, []):
                    self._tags[tag].remove(tool_name)
            self.logger.info("注销工具: %s", tool_name)
            return True

    def get_tool(self, tool_name: str) -> Optional[BaseTool]:
        """获取工具实例"""
        with self._lock:
            return self._tools.get(tool_name)

    def has_tool(self, tool_name: str) -> bool:
        """检查工具是否存在"""
        with self._lock:
            return tool_name in self._tools

    def execute(self, tool_name: str, **kwargs) -> Any:
        """执行工具

        Args:
            tool_name: 工具名称
            **kwargs: 工具参数

        Returns:
            工具执行结果

        Raises:
            ValueError: 工具不存在或已禁用
        """
        tool = self.get_tool(tool_name)
        if not tool:
            raise ValueError(f"工具不存在: {tool_name}")
        if tool.get_status() == ToolStatus.DISABLED:
            raise ValueError(f"工具已禁用: {tool_name}")
        return tool.execute(**kwargs)

    def list_tools(self, category: Optional[ToolCategory] = None,
                   include_experimental: bool = False) -> List[ToolMetadata]:
        """列出工具

        Args:
            category: 按类别过滤
            include_experimental: 是否包含实验性工具

        Returns:
            工具元数据列表
        """
        with self._lock:
            tools = list(self._tools.values())
            if category:
                tools = [t for t in tools if t.metadata.category == category]
            if not include_experimental:
                tools = [t for t in tools if not t.metadata.experimental]
            return [t.metadata for t in tools]

    def search_tools(self, query: str) -> List[ToolMetadata]:
        """搜索工具

        Args:
            query: 搜索关键词

        Returns:
            匹配的工具元数据列表
        """
        query_lower = query.lower()
        results = []
        with self._lock:
            for tool in self._tools.values():
                meta = tool.metadata
                if (query_lower in meta.name.lower() or
                        query_lower in meta.description.lower() or
                        any(query_lower in tag for tag in meta.tags)):
                    results.append(meta)
        return results

    def get_by_tag(self, tag: str) -> List[ToolMetadata]:
        """按标签获取工具"""
        with self._lock:
            tool_names = self._tags.get(tag, [])
            return [self._tools[name].metadata
                    for name in tool_names if name in self._tools]

    def get_all_stats(self) -> Dict[str, ToolStats]:
        """获取所有工具的统计信息"""
        with self._lock:
            return {name: tool.get_stats()
                    for name, tool in self._tools.items()}

    def get_stats(self, tool_name: str) -> Optional[ToolStats]:
        """获取指定工具的统计信息"""
        tool = self.get_tool(tool_name)
        return tool.get_stats() if tool else None

    def recommend_tools(self, context: Dict[str, Any] = None) -> List[ToolMetadata]:
        """推荐工具 - 简单的基于上下文的推荐

        子类可重写此方法实现更复杂的推荐逻辑。
        """
        if not context:
            return self.list_tools()[:5]
        recommendations = []
        task_type = str(context.get("task_type", ""))
        action = str(context.get("action", ""))
        if "open" in action or "browser" in task_type:
            recommendations.extend(self.list_tools(ToolCategory.BROWSER))
        if "screen" in action or "capture" in action:
            recommendations.extend(self.list_tools(ToolCategory.SCREEN))
        if "input" in action or "type" in action or "click" in action:
            recommendations.extend(self.list_tools(ToolCategory.INPUT))
        if "game" in task_type:
            recommendations.extend(self.list_tools(ToolCategory.GAME))
        seen = set()
        unique = []
        for tool in recommendations:
            if tool.name not in seen:
                seen.add(tool.name)
                unique.append(tool)
        return unique[:5]

    def __len__(self) -> int:
        with self._lock:
            return len(self._tools)

    def __contains__(self, tool_name: str) -> bool:
        return self.has_tool(tool_name)
