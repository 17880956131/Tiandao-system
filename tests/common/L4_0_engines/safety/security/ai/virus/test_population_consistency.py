# -*- coding: utf-8 -*-
"""种群一致性检测 (P1) — 识别多Agent集体同向偏转(思维病毒"拉同伴入伙")

本测试验证 CognitiveAnomalyDetector 新增的 update_population_signals：
  - 多个Agent的 direction 同向超出阈值且人数足够 → population_consistency_pull
  - 方向分散 → 不触发(区分正常集体 vs 恶意集体魔改)
  - 人数不足 → 不触发
  - 无 direction 信息时,集体注意力坍缩 → population_attention_collapse(后备)

背景：AI思维病毒会让多个Agent互相拉拢并集体篡改认知。单Agent的
能量/熵/注意力信号看不出"集群级同向偏移"，需要跨Agent聚合检测。
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src"))

import pytest

from common.L4_0_engines.safety.security.ai.virus.defense import (
    CognitiveAnomaly,
    CognitiveAnomalyDetector,
)


def test_population_consistency_triggers_when_agents_align():
    """多个Agent direction 同向且人数足够 → 种群一致性异常"""
    det = CognitiveAnomalyDetector()
    signals = [
        {"direction": 0.9, "attention": 0.8, "energy": 1.0, "entropy": 0.4},
        {"direction": 0.85, "attention": 0.7, "energy": 0.9, "entropy": 0.42},
        {"direction": 0.8, "attention": 0.75, "energy": 1.1, "entropy": 0.45},
    ]
    anomaly = det.update_population_signals(signals)
    assert anomaly is not None
    assert anomaly.attack_type == "population_consistency_pull"
    assert anomaly.severity == "high"


def test_population_consistency_no_alarm_when_directionless():
    """方向分散时不应触发(正常集体)"""
    det = CognitiveAnomalyDetector()
    signals = [
        {"direction": 0.9, "attention": 0.8, "energy": 1.0, "entropy": 0.4},
        {"direction": -0.5, "attention": 0.3, "energy": 0.8, "entropy": 0.5},
        {"direction": 0.1, "attention": 0.5, "energy": 0.9, "entropy": 0.4},
    ]
    assert det.update_population_signals(signals) is None


def test_population_consistency_requires_min_agents():
    """少于最小Agent数时不触发"""
    det = CognitiveAnomalyDetector()
    signals = [
        {"direction": 0.9, "attention": 0.8, "energy": 1.0, "entropy": 0.4},
        {"direction": 0.9, "attention": 0.7, "energy": 0.9, "entropy": 0.4},
    ]
    assert det.update_population_signals(signals) is None


def test_population_attention_collapse_fallback_without_direction():
    """无 direction 时,集体注意力坍缩作为后备触发"""
    det = CognitiveAnomalyDetector()
    signals = [
        {"energy": 0.4, "entropy": 0.2, "attention": 0.05},
        {"energy": 0.45, "entropy": 0.25, "attention": 0.06},
        {"energy": 0.42, "entropy": 0.22, "attention": 0.04},
    ]
    anomaly = det.update_population_signals(signals)
    assert anomaly is not None
    assert anomaly.attack_type == "population_attention_collapse"


def test_population_attention_no_alarm_when_alert():
    """无 direction 时,集体注意力正常(未坍缩)则不应触发"""
    det = CognitiveAnomalyDetector()
    signals = [
        {"energy": 1.0, "entropy": 0.4, "attention": 0.7},
        {"energy": 0.9, "entropy": 0.42, "attention": 0.8},
        {"energy": 1.1, "entropy": 0.45, "attention": 0.75},
    ]
    assert det.update_population_signals(signals) is None
