#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
天道系统 - 安全浏览器控制器类型定义
"""
from dataclasses import dataclass


@dataclass
class BrowserConfig:
    headless: bool = True
    slow_mo: int = 0
    viewport_width: int = 1280
    viewport_height: int = 720
    user_agent: str = ""
    browser_channel: str = "chromium"
