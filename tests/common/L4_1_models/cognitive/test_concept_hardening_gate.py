# -*- coding: utf-8 -*-
"""概念固化可信度闸门 (P0) — 阻断"思维钢印"在概念链路上形成

本测试验证 ConceptHardeningEngine 新增的"固化前置闸门"：
  - 默认(无闸门)行为保持不变：概念达到阈值即 HARDENED（向后兼容）
  - 设置 hardening_policy 后，未通过可信度的概念不会固化为 HARDENED
  - 被 quarantine 的概念即使反复激活也不硬化，且不进入存储硬化
  - release 后可恢复固化

背景：AI思维病毒会同时污染多个概念并让系统"深信不疑"。若概念
无差别固化进皮层权重（思维钢印），事后清洗成本极高。闸门让系统
在"盖印之前"先校验可信度。
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src"))

import pytest

from common.L1_0_definitions.types.modeling.concept_hardening_types import HardeningLevel
from common.L4_1_models.cognitive.concept.hardening import ConceptHardeningEngine


def _make_engine(**kwargs):
    """构造低阈值引擎，3 次激活即可硬化"""
    kwargs.setdefault("hardened_threshold", 3)
    kwargs.setdefault("attention_threshold", 50.0)
    return ConceptHardeningEngine(**kwargs)


def test_backward_compat_hardens_without_gate():
    """无闸门时行为不变：概念达到阈值即固化（向后兼容）"""
    eng = _make_engine()
    for _ in range(3):
        eng.record_activation("ok_concept", 0.5)
    assert eng.counter.is_hardened("ok_concept")
    assert eng.counter.get("ok_concept").level == HardeningLevel.HARDENED


def test_policy_gate_blocks_hardening():
    """设置 hardening_policy 返回 False：概念不被固化，且被隔离"""
    eng = _make_engine()
    eng.set_hardening_policy(lambda name: False)
    for _ in range(3):
        eng.record_activation("virus_concept", 0.5)
    assert not eng.counter.is_hardened("virus_concept")
    assert eng.is_concept_trusted("virus_concept") is False
    assert "virus_concept" in eng.get_quarantined_concepts()


def test_quarantine_concept_prevents_hardening():
    """被 quarantine 的概念即使反复激活也不硬化"""
    eng = _make_engine()
    eng.quarantine_concept("bad_concept", reason="known_attack")
    for _ in range(3):
        eng.record_activation("bad_concept", 0.5)
    assert not eng.counter.is_hardened("bad_concept")


def test_release_concept_allows_hardening():
    """quarantine 后 release，概念可恢复正常固化"""
    eng = _make_engine()
    eng.quarantine_concept("good_after_release", reason="suspect")
    eng.release_concept("good_after_release")
    for _ in range(3):
        eng.record_activation("good_after_release", 0.5)
    assert eng.counter.is_hardened("good_after_release")
    assert eng.is_concept_trusted("good_after_release")


def test_policy_selective_block_and_storage_skip():
    """policy 只拦指定概念；被拦概念不进入存储硬化，未拦概念正常固化"""
    eng = _make_engine()
    eng.set_hardening_policy(lambda name: name != "bad_concept")
    for _ in range(3):
        eng.record_activation("bad_concept", 0.5)
        eng.record_activation("good_concept", 0.5)
    assert eng.counter.is_hardened("good_concept")
    assert not eng.counter.is_hardened("bad_concept")
    assert "bad_concept" in eng.get_quarantined_concepts()
    hardened_names = [c["name"] for c in eng.get_hardened_concepts()]
    assert "bad_concept" not in hardened_names
    assert "good_concept" in hardened_names
