# -*- coding: utf-8 -*-
"""
向后兼容层 - 从拆分后的子模块重新导出

原始 command_system.py 已拆分为:
  command_core.py
"""

from .core import CommandSystem

__all__ = ['CommandSystem']


def create_command_system() -> CommandSystem:
    return CommandSystem()
