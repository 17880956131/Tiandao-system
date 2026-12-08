"""
STC框架核心组件
"""

from .stc_framework import STCFramework, get_stc_framework
from .component_manager import ComponentManager, get_component_manager
from .config_manager import STCConfigManager, get_config_manager

__all__ = [
    'STCFramework',
    'get_stc_framework',
    'ComponentManager',
    'get_component_manager',
    'STCConfigManager',
    'get_config_manager'
]
