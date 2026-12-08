# -*- coding: utf-8 -*-
"""
游戏工具提供者子模块

包含：GameTools（游戏操作工具）
从 tool_providers.py 拆分，行数 ≤200
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import time
from typing import List

from .tool_types import ToolCategory, ToolParameter
from .tool_base import BaseTool
from .function_tool import FunctionTool


class GameTools(ToolBase):
    def __init__(self, virtual_screen_os=None):
        self.virtual_screen = virtual_screen_os

    def get_tools(self) -> List[BaseTool]:
        move_params = [ToolParameter(
            name="direction", type="string", description="方向",
            enum_values=["left", "right", "up", "down"])]
        tools = []
        tools.append(FunctionTool(
            name="move", description="移动角色",
            func=lambda direction: self._move(direction),
            category=ToolCategory.GAME, parameters=move_params))
        tools.append(FunctionTool(
            name="jump", description="跳跃",
            func=lambda: self._jump(), category=ToolCategory.GAME))
        tools.append(FunctionTool(
            name="attack", description="攻击",
            func=lambda: self._attack(), category=ToolCategory.GAME))
        tools.append(FunctionTool(
            name="wait_action", description="等待/停止",
            func=lambda duration: self._wait(duration),
            category=ToolCategory.GAME,
            parameters=[ToolParameter(
                name="duration", type="number",
                description="等待秒数", default=1.0)]))
        return tools

    def _move(self, direction: str):
        if self.virtual_screen:
            return self.virtual_screen.execute_action(f'move_{direction}')
        return False

    def _jump(self):
        if self.virtual_screen:
            return self.virtual_screen.execute_action('jump')
        return False

    def _attack(self):
        if self.virtual_screen:
            return self.virtual_screen.execute_action('attack')
        return False

    def _wait(self, duration: float):
        if self.virtual_screen:
            time.sleep(duration)
            return True
        return False
