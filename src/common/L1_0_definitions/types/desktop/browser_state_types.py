# -*- coding: utf-8 -*-
"""Webwright 浏览器适配器 — 类型定义（L1 定义层）

从 L4_0_engines.desktop.webwright.browser.adapter 下沉的纯数据类型，包含：
  - BrowserState: 浏览器状态
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class BrowserState:
    cookies: Dict[str, str] = field(default_factory=dict)
    local_storage: Dict[str, str] = field(default_factory=dict)
    current_url: str = ""
    session_id: str = ""
    user_agent: str = ""
    viewport: Dict[str, int] = field(default_factory=lambda: {"width": 1920, "height": 1080})
