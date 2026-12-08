# -*- coding: utf-8 -*-
"""
函数工具子模块

包含：FunctionTool（函数工具包装器）
从 registry_core.py 拆分，行数 ≤200
"""

import inspect
from typing import Any, Callable, List, Optional

from .tool_types import ToolCategory, ToolParameter, ToolMetadata
from .tool_base import BaseTool


# DEPRECATED: Use common.L3_0_base.tool_registry.FunctionTool instead
class FunctionTool(BaseTool):
    """
    .. deprecated::
        请使用 :class:`foundation.L3_0_base.tool_registry.FunctionTool` 代替。
        此版本将在未来版本中移除。

    函数工具包装器
    """
    _func: 'Any' = None
    def __init__(self, name: str, description: str,
                 func: Callable, category: ToolCategory = ToolCategory.UTILITY,
                 parameters: Optional[List[ToolParameter]] = None,
                 tags: Optional[List[str]] = None,
                 experimental: bool = False):
        metadata = ToolMetadata(
            name=name,
            description=description,
            category=category,
            parameters=parameters or self._extract_parameters(func),
            tags=list(tags or []),
            experimental=experimental,
        )
        super().__init__(metadata)
        self.func = func

    def _extract_parameters(self, func: Callable) -> List[ToolParameter]:
        params = []
        sig = inspect.signature(func)
        for name, param in sig.parameters.items():
            if name == 'self':
                continue
            param_type = "string"
            if param.annotation == int:
                param_type = "int"
            elif param.annotation == float:
                param_type = "number"
            elif param.annotation == bool:
                param_type = "boolean"
            elif param.annotation in (list, List):
                param_type = "array"
            elif param.annotation in (dict, dict):
                param_type = "object"
            params.append(ToolParameter(
                name=name, type=param_type,
                description=f"参数 {name}",
                required=param.default == inspect.Parameter.empty,
                default=(param.default
                         if param.default != inspect.Parameter.empty else None)
            ))
        return params

    def _execute_impl(self, **kwargs) -> Any:
        return self.func(**kwargs)
