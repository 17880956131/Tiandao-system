# -*- coding: utf-8 -*-
"""
@system_boundary: C4 桌面监控循环 (Desktop Monitor Loop)

职责: 周期性采集桌面画面，分析用户行为，做出动作决策
数据流: 虚拟屏截图 → 视觉分析 → 动作决策 → 执行反馈 → 训练
依赖模型: ✅ (通过 ModelSystemBridge)

使用:
    loop = DesktopMonitorLoop()
    loop.tick()  # 周期性调用
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from common.L4_0_engines.bridge.model_system_bridge import get_model_system_bridge

bridge = get_model_system_bridge()
logger = logging.getLogger("desktop_loop")


class DesktopMonitorLoop:
    """桌面监控循环 — 周期性采集分析桌面画面并做出决策"""

    def __init__(self, tick_interval_ms: int = 2000):
        self._tick_interval = tick_interval_ms / 1000.0
        self._last_tick = 0.0
        self._tick_count = 0
        self._screenshot_history: list = []

    def tick(self, screenshot: Optional[Any] = None) -> Dict[str, Any]:
        """执行一次桌面监控循环

        通过桥接器进行推理和训练，不直接操作 L4 模型。
        """
        now = time.time()
        if now - self._last_tick < self._tick_interval:
            return {"status": "skipped", "reason": "too_soon"}

        self._last_tick = now
        self._tick_count += 1

        # 通过桥接器推理
        result = bridge.infer("desktop_frame",
                              sensory_context=screenshot)

        # 通过桥接器训练
        train_result = bridge.train_step("desktop_observation")

        return {
            "tick": self._tick_count,
            "inference": result.text,
            "train_loss": train_result.get("loss"),
            "status": "ok",
        }

    def get_state(self) -> Dict[str, Any]:
        return bridge.get_cognitive_state()
