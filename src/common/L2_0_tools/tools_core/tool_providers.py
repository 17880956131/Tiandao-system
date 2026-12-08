# -*- coding: utf-8 -*-
"""
工具提供者子模块

包含：VirtualScreenTools、BrowserTools
GameTools 已拆分至 game_tools.py
从 registry_factory.py 拆分，行数 ≤200
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

from typing import List

from .tool_types import ToolCategory, ToolParameter
from .tool_base import BaseTool
from .function_tool import FunctionTool


class VirtualScreenTools(ToolBase):
    def __init__(self, virtual_screen_os=None):
        self.virtual_screen = virtual_screen_os

    def get_tools(self) -> List[BaseTool]:
        tools = []
        tools.append(FunctionTool(
            name="capture_screen", description="捕获全屏截图",
            func=lambda: self._capture_screen() if self.virtual_screen else None,
            category=ToolCategory.SCREEN))
        tools.append(FunctionTool(
            name="capture_window", description="捕获指定窗口截图",
            func=lambda title: self._capture_window(
                title) if self.virtual_screen else None,
            category=ToolCategory.SCREEN,
            parameters=[ToolParameter(
                name="title", type="string", description="窗口标题")]))
        tools.append(FunctionTool(
            name="switch_window", description="切换到指定窗口",
            func=lambda title: self._switch_window(
                title) if self.virtual_screen else False,
            category=ToolCategory.SCREEN,
            parameters=[ToolParameter(
                name="title", type="string", description="窗口标题")]))
        tools.append(FunctionTool(
            name="list_windows", description="列出所有窗口",
            func=lambda: self._list_windows() if self.virtual_screen else [],
            category=ToolCategory.SCREEN))
        tools.append(FunctionTool(
            name="press_key", description="按键",
            func=lambda key: self._press_key(
                key) if self.virtual_screen else False,
            category=ToolCategory.INPUT,
            parameters=[ToolParameter(
                name="key", type="string", description="按键名称",
                enum_values=["up", "down", "left",
                             "right", "space", "enter", "escape"])]))
        tools.append(FunctionTool(
            name="click", description="点击",
            func=lambda x, y: self._click(
                x, y) if self.virtual_screen else False,
            category=ToolCategory.INPUT,
            parameters=[
                ToolParameter(name="x", type="int", description="X坐标"),
                ToolParameter(name="y", type="int", description="Y坐标")]))
        return tools

    def _capture_screen(self):
        screen = self.virtual_screen.capture_screen()
        return {"captured": True, "size": screen.size if screen else None}

    def _capture_window(self, title: str):
        self.virtual_screen.capture_window(title)
        return {"captured": True, "window": title}

    def _switch_window(self, title: str):
        return self.virtual_screen.switch_window(title)

    def _list_windows(self):
        windows = self.virtual_screen.list_all_windows()
        return [{"title": w.title, "state": w.state.value} for w in windows]

    def _press_key(self, key: str):
        return self.virtual_screen.input_controller.press_key(key)

    def _click(self, x: int, y: int):
        return self.virtual_screen.input_controller.click(x, y)


class BrowserTools(ToolBase):
    def __init__(self, virtual_screen_os=None):
        self.virtual_screen = virtual_screen_os

    def get_tools(self) -> List[BaseTool]:
        tools = []
        tools.append(FunctionTool(
            name="open_url", description="打开URL",
            func=lambda url: self._open_url(url),
            category=ToolCategory.BROWSER,
            parameters=[ToolParameter(
                name="url", type="string", description="网址")]))
        tools.append(FunctionTool(
            name="refresh_page", description="刷新页面",
            func=lambda: self._refresh(),
            category=ToolCategory.BROWSER))
        tools.append(FunctionTool(
            name="scroll_page", description="滚动页面",
            func=lambda amount: self._scroll(amount),
            category=ToolCategory.BROWSER,
            parameters=[ToolParameter(
                name="amount", type="int", description="滚动量(像素)")]))
        return tools

    def _open_url(self, url: str):
        if self.virtual_screen:
            return self.virtual_screen.open_browser(url)
        return False

    def _refresh(self):
        if self.virtual_screen:
            return self.virtual_screen.input_controller.press_key('F5')
        return False

    def _scroll(self, amount: int):
        if self.virtual_screen:
            return self.virtual_screen.input_controller.scroll(amount)
        return False
