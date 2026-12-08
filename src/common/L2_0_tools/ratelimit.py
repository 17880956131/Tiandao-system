# -*- coding: utf-8 -*-
"""进程内滑动窗口限流工具（L2 工具层）

规则 J 提炼（2026-08-14）：原 `_RateLimit` 同实现平铺 4 处
（external_soul_bridge / local_stt_bridge / modality_align_trainer / third_party_tts），
提炼为本共享工具，各模块 import 复用。行为与旧实现完全一致（滑动窗口 60s）。

配置驱动：调用方从环境变量/配置读取 per_min 传入，本工具不硬编码。
"""
from __future__ import annotations

import time
from typing import List


class RateLimit:
    """进程内滑动窗口限流（L12 流量控制）

    Args:
        per_min: 每分钟允许次数（下限 0.1，避免除零/全禁歧义）
    """

    def __init__(self, per_min: float = 2.0):
        self.per_min = max(0.1, float(per_min))
        self._window: List[float] = []

    def allow(self) -> bool:
        """尝试放行一次；超限返回 False，不阻塞。"""
        now = time.time()
        self._window = [t for t in self._window if now - t < 60.0]
        if len(self._window) >= max(1, int(self.per_min)):
            return False
        self._window.append(now)
        return True

    def remaining(self) -> int:
        """当前窗口剩余可放行次数（观察用）。"""
        now = time.time()
        self._window = [t for t in self._window if now - t < 60.0]
        return max(0, max(1, int(self.per_min)) - len(self._window))


# 兼容别名：旧模块按 `_RateLimit` 类名导入时使用
_RateLimit = RateLimit

__all__ = ["RateLimit", "_RateLimit"]
