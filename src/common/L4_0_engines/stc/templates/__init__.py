"""
STC模板模块
"""

from .standard_template import StandardTemplate
from .template_manager import TemplateManager, get_template_manager
from .template_registry import TemplateRegistry, get_template_registry

__all__ = [
    'StandardTemplate',
    'TemplateManager',
    'get_template_manager',
    'TemplateRegistry',
    'get_template_registry'
]
