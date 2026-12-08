"""
STC执行引擎模块
"""

from .execution_engine import ExecutionEngine, get_execution_engine
from .task_scheduler import STCTaskScheduler, get_task_scheduler  # [修复 2026-08-17 代码内部死引用专项] TaskScheduler → STCTaskScheduler
from .resource_manager import ResourceManager, get_resource_manager

__all__ = [
    'ExecutionEngine',
    'get_execution_engine',
    'STCTaskScheduler',
    'get_task_scheduler',
    'ResourceManager',
    'get_resource_manager'
]
