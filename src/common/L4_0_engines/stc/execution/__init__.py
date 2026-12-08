"""
STC执行层适配器模块
将现有的execution_layer集成到STC框架中
"""

from .adapter import ExecutionAdapter, get_execution_adapter

__all__ = [
    'ExecutionAdapter',
    'get_execution_adapter'
]
