# -*- coding: utf-8 -*-
"""虚拟屏子模块

包含:
  - screen_capture.py    — 屏幕捕获
  - action_dispatcher.py — 动作分发
  - interface.py         — 统一虚拟屏接口 (VirtualScreenInterface)
"""
from .interface import VirtualScreenInterface, VirtualScreenFactory, create_virtual_screen
from .screen_capture import ScreenCapture, create_screen_capture
from .action_dispatcher import ActionDispatcher, create_action_dispatcher

__all__ = [
    "VirtualScreenInterface", "VirtualScreenFactory", "create_virtual_screen",
    "ScreenCapture", "create_screen_capture",
    "ActionDispatcher", "create_action_dispatcher",
]
