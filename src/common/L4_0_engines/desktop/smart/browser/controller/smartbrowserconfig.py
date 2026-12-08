# -*- coding: utf-8 -*-
"""
smart_browser_controller - SmartBrowserConfig
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.desktop.smart.browser.controller.browsermode import BrowserMode

#!/usr/bin/env python
# -*- coding: utf-8 -*-


class SmartBrowserConfig(BaseModule):
    """智能浏览器配置"""
    default_mode: BrowserMode = BrowserMode.AUTO
    idle_threshold_seconds: float = 5.0      # 空闲阈值（秒）
    poll_interval: float = 0.5              # 状态检测间隔
    show_transition_notice: bool = True     # 显示切换提示
    transition_animation: bool = True        # 切换动画


