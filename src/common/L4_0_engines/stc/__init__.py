"""
STC标准化建造模板框架
Standard Template Construction Framework
"""

from .core.stc_framework import STCFramework, get_stc_framework
from .engine.execution_engine import ExecutionEngine, get_execution_engine
from .tasks.manager import TaskManager, get_task_manager
from .templates.standard_template import StandardTemplate
from .hardware import HardwareDesignEngine, get_hardware_design_engine, HardwareTemplate, ComponentLibrary

__version__ = "1.0.0"
__all__ = [
    'STCFramework',
    'get_stc_framework',
    'ExecutionEngine',
    'get_execution_engine',
    'TaskManager',
    'get_task_manager',
    'StandardTemplate',
    'HardwareDesignEngine',
    'get_hardware_design_engine',
    'HardwareTemplate',
    'ComponentLibrary'
]
