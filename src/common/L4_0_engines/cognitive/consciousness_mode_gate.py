# -*- coding: utf-8 -*-
"""
意识态模式门（魂侧）— Phase 10-模式修复 补丁模块

背景（用户追问"什么时候才是自主模式，由谁判断"）：现状魂侧
evaluate_auto_mode 只按"交互空闲"判定（空闲→静息→睡眠），**没判"清醒"**——
空闲但意识态清醒稳定时也被误降级为静息/睡眠，自主活动被抑制。

修复：把意识态清醒稳定 gate（coherence/entropy/stability，Phase 10-意识态决策
已在 ConsciousnessDecisionGateway 实现）接入魂侧模式进入判定——
  自主活动 = 用户授权 ∧ 空闲 ∧ 意识态清醒稳定（本模块判定"清醒稳定"）

本模块（魂侧逻辑，common 共享层）：auto_ready() 返回"意识态清醒稳定"布尔。
复用 ConsciousnessDecisionGateway._metrics/_gate，不重造判定。
L8：网关不可用 → False（不自主，安全默认）。
"""
from __future__ import annotations

import logging
from typing import Tuple

logger = logging.getLogger("ConsciousnessModeGate")

_failed = False


def auto_ready() -> Tuple[bool, dict]:
    """意识态清醒稳定判定（魂侧：我清不清醒，能不能自主）

    Returns:
        (ready, metrics)：ready=True 且 metrics 含 coherence/entropy/stability
    """
    global _failed
    try:
        from common.L4_0_engines.cognitive.consciousness_decision import (
            ConsciousnessDecisionGateway,
        )
        gw = ConsciousnessDecisionGateway.get_instance()
        if gw is None or not getattr(gw, "ok", False):
            return False, {"ok": False, "reason": "决策网关不可用（L8 不自主）"}
        metrics = gw._metrics()
        ready = bool(gw._gate(metrics))
        return ready, metrics
    except Exception as e:  # noqa: BLE001 — L8：失败不 crash，安全默认不自主
        if not _failed:
            logger.warning("意识态模式门判定失败(L8 不自主): %s", e)
            _failed = True
        return False, {"ok": False, "reason": f"{type(e).__name__}: {e}"}


__all__ = ["auto_ready"]
