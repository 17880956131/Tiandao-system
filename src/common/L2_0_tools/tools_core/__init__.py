# -*- coding: utf-8 -*-
"""
工具模块 - PEP 562 延迟导入

使用 __getattr__ 实现延迟加载，避免启动时全部导入
"""

import sys as _sys


__all__ = [
    'ToolCategory',
    'ToolStatus',
    'ToolCapability',
    'ToolParameter',
    'ToolMetadata',
    'ToolExecution',
    'ToolStats',
    'BaseTool',
    'FunctionTool',
    'CacheEntry',
    'LRUCache',
    'ExecutionCache',
    'RecommendationCache',
    'SearchCache',
    'smart_format',
    'ToolResult',
    'ToolCache',
    'CodeRunner',
    'file_read',
    'file_write',
    'file_patch',
    'VirtualScreenTools',
    'BrowserTools',
    'GameTools',
    'ToolFactory',
    'ToolSystem',
    'create_tool_system',
]

_MODULE_MAP = {
    'ToolCategory': '.tool_types',
    'ToolStatus': '.tool_types',
    'ToolCapability': '.tool_types',
    'ToolParameter': '.tool_types',
    'ToolMetadata': '.tool_types',
    'ToolExecution': '.tool_types',
    'ToolStats': '.tool_types',
    'BaseTool': '.tool_base',
    'FunctionTool': '.function_tool',
    'CacheEntry': '.cache_core',
    'LRUCache': '.cache_core',
    'ExecutionCache': '.cache_specialized',
    'RecommendationCache': '.cache_specialized',
    'SearchCache': '.cache_specialized',
    'smart_format': '.tool_runner',
    'ToolResult': '.tool_runner',
    'ToolCache': '.tool_runner',
    'CodeRunner': '.code_runner',
    'file_read': '.tool_fileops',
    'file_write': '.tool_fileops',
    'file_patch': '.tool_fileops',
    'VirtualScreenTools': '.tool_providers',
    'BrowserTools': '.tool_providers',
    'GameTools': '.game_tools',
    'ToolFactory': '.factory_core',
    'ToolSystem': '.cache_core',
    'tool_system': '.cache_core',
}


def __getattr__(name: str):
    if name in _MODULE_MAP:
        import importlib
        mod = importlib.import_module(_MODULE_MAP[name], __package__)
        attr = getattr(mod, name)
        setattr(_sys.modules[__name__], name, attr)
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
