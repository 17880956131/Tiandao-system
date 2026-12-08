"""
STC自动化适配器模块
将现有的automation_system功能集成到STC框架中
"""

from .adapter import AutomationAdapter, get_automation_adapter
from .tasks import AutomationTasks

__all__ = [
    'AutomationAdapter',
    'get_automation_adapter',
    'AutomationTasks'
]
