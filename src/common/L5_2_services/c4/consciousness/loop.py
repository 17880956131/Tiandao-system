# -*- coding: utf-8 -*-
"""
@system_boundary: C4 意识循环 (Consciousness Loop)

职责: 周期性运行意识推理循环，驱动希尔伯特矩阵状态更新
数据流: 希尔伯特状态 → 认知矩阵 Born 概率 → 意识场输出
依赖模型: ✅ (通过 ModelSystemBridge)

使用:
    loop = L5C4ConsciousnessLoop()
    loop.tick()  # 每 500ms 调用一次
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

from common.L4_0_engines.bridge.model_system_bridge import get_model_system_bridge

bridge = get_model_system_bridge()
logger = logging.getLogger("consciousness_loop")


class L5C4ConsciousnessLoop:
    """意识循环 — 周期性驱动全脑希尔伯特矩阵状态演化"""

    def __init__(self, tick_interval_ms: int = 500):
        self._tick_interval = tick_interval_ms / 1000.0
        self._last_tick = 0.0
        self._tick_count = 0

    def tick(self) -> Dict[str, Any]:
        """执行一次意识循环迭代

        通过桥接器获取当前意识状态，不直接操作 L4 模型。
        """
        now = time.time()
        if now - self._last_tick < self._tick_interval:
            return {"status": "skipped", "reason": "too_soon"}

        self._last_tick = now
        self._tick_count += 1

        cognitive_state = bridge.get_cognitive_state()
        brain_activity = bridge.get_brain_activity()

        return {
            "tick": self._tick_count,
            "cognitive_state": cognitive_state,
            "brain_activity": brain_activity,
            "status": "ok",
        }

    def get_state(self) -> Dict[str, Any]:
        return bridge.get_cognitive_state()
