# -*- coding: utf-8 -*-
"""
进程内滑动窗口限流工具验证（2026-08-14 规则 J 提炼转正）

来源：代码库独立审计登记与规则更新专项方案 §4.2①
- `_RateLimit` 原 4 份拷贝（external_soul_bridge/local_stt_bridge/modality_align_trainer/third_party_tts）
  提炼为共享类 common.L2_0_tools.ratelimit.RateLimit
- 转正前仅一次性脚本 `_tmp_verify_ratelimit.py`（已删除），本次补 pytest 回归

验证点:
  V1 基本放行/超限拒绝（滑动窗口 60s）
  V2 per_min 下限保护（0.1，避免除零/全禁歧义）
  V3 remaining() 观察剩余额度
  V4 4 个消费模块的 _RateLimit 均指向共享类（同源断言）
  V5 窗口过期后额度恢复（模拟时间推进）
"""
from __future__ import annotations

import pytest

from common.L2_0_tools.ratelimit import RateLimit, _RateLimit


# ── V1: 基本限流 ──

def test_allow_then_reject_after_limit():
    """V1: 允许直到达到上限，然后拒绝"""
    r = RateLimit(per_min=2)
    assert r.allow() is True
    assert r.allow() is True
    assert r.allow() is False  # 已到 2/min 上限


# ── V2: per_min 下限 ──

def test_per_min_floor():
    """V2: per_min 下限 0.1——小于 0.1 的值被钳制，不会全禁或除零"""
    r = RateLimit(per_min=0.0)
    # 0.0 → max(0.1, 0.0) = 0.1 → max(1, int(0.1)) = 1 → 仍允许 1 次
    assert r.allow() is True
    r2 = RateLimit(per_min=-5)
    assert r2.allow() is True


# ── V3: remaining 观察 ──

def test_remaining():
    """V3: remaining() 返回当前窗口剩余额度"""
    r = RateLimit(per_min=3)
    assert r.remaining() == 3
    r.allow()
    assert r.remaining() == 2
    r.allow()
    r.allow()
    assert r.remaining() == 0


# ── V4: 4 模块同源 ──

def test_four_modules_share_same_class():
    """V4: 4 个消费模块的 _RateLimit 均指向共享类（提炼无残留）"""
    from common.L4_0_engines.cognitive.external_soul_bridge import _RateLimit as A
    from common.L4_0_engines.cognitive.local_stt_bridge import _RateLimit as B
    from common.L4_0_engines.cognitive.modality_align_trainer import _RateLimit as C
    from common.L4_0_engines.cognitive.third_party_tts import _RateLimit as D

    assert A is RateLimit
    assert B is RateLimit
    assert C is RateLimit
    assert D is RateLimit
    assert _RateLimit is RateLimit  # 兼容别名


# ── V5: 窗口过期恢复 ──

def test_window_expiry_recovers(monkeypatch):
    """V5: 60s 窗口过期后额度恢复（模拟时间推进）"""
    import common.L2_0_tools.ratelimit as ratelimit_mod

    clock = [1_000_000.0]
    monkeypatch.setattr(ratelimit_mod.time, "time", lambda: clock[0])

    r = RateLimit(per_min=1)
    assert r.allow() is True
    assert r.allow() is False  # 窗口内上限 1

    # 时间推进 61s 后：旧记录过期，allow 恢复
    clock[0] += 61.0
    assert r.allow() is True
    assert r.allow() is False
