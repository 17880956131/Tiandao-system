"""
STC接口模块
"""

from .base import BaseInterface
from .http import HTTPInterface
from .cli import CLIInterface
from .api import APIInterface

__all__ = [
    'BaseInterface',
    'HTTPInterface',
    'CLIInterface',
    'APIInterface'
]
