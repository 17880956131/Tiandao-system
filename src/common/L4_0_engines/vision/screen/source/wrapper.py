# -*- coding: utf-8 -*-
"""屏幕源封装"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
import numpy as np  # [P503] 缺此 import → capture() np.array NameError → 帧恒 0 → 感知源空（"写了≠真正接入"）

_logger = get_logger("perception.screen")

class ScreenSourceWrapper(BaseModule):
    """屏幕源封装 - 对 mss 桌面捕获的轻量封装"""

    def __init__(self):
        self._sct = None
        self._available = False
        self._width = 1920
        self._height = 1080
        self._init_screen()

    def _init_screen(self):
        """初始化屏幕捕获"""
        try:
            import mss
            self._sct = mss.mss()
            if len(self._sct.monitors) > 1:
                monitor = self._sct.monitors[1]
                self._width = monitor['width']
                self._height = monitor['height']
            self._available = True
            _logger.info("[ScreenSource] 屏幕捕获就绪: %dx%d",
                        self._width, self._height)
        except ImportError as e:
            _logger.debug("_init_screen 执行失败: %s", e)
            _logger.warning("[ScreenSource] mss 未安装，屏幕感知不可用")
        except Exception as e:
            _logger.warning("[ScreenSource] 初始化失败: %s", str(e)[:80])

    def capture(self) -> Optional[np.ndarray]:
        """捕获一帧屏幕图像"""
        if not self._available or self._sct is None:
            return None

        try:
            monitor = (self._sct.monitors[1]
                      if len(self._sct.monitors) > 1
                      else self._sct.monitors[0])
            screenshot = self._sct.grab(monitor)
            frame = np.array(screenshot)
            if frame.shape[2] == 4:
                frame = frame[:, :, :3]
            return frame
        except Exception as e:
            _logger.debug("[ScreenSource] 捕获失败: %s", str(e)[:40])
            return None

    @property
    def available(self) -> bool:
        return self._available

    def close(self):
        """释放屏幕捕获"""
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception as e:
                _logger.warning("close 执行失败: %s", e)
            self._sct = None


# 感知系统适配器 - 核心类
