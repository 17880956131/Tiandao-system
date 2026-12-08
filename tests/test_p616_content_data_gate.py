# -*- coding: utf-8 -*-
"""[P616] 内容级数据门单测（规则T：不用绝对路径）。"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from common.L4_0_engines.training.whole_brain.content_data_gate import evaluate_vision


def test_empty_detections_dropped():
    r = evaluate_vision([])
    assert r["qualified"] is False
    assert r["reason"] == "no_boxes"


def test_low_conf_dropped():
    # 多框但置信度全低 → n_boxes=0 → no_boxes
    r = evaluate_vision([{"label": "person", "conf": 0.1, "box": [0, 0, 10, 10]}])
    assert r["qualified"] is False
    assert r["reason"] == "no_boxes"


def test_qualified_boxes():
    r = evaluate_vision([{"label": "person", "conf": 0.9, "box": [0, 0, 10, 10]}])
    assert r["qualified"] is True
    assert r["n_boxes"] >= 1


def test_feature_norm_fallback():
    r = evaluate_vision([], feature_norm=5.0)
    assert r["qualified"] is True
    assert r["reason"] == "ok_feature_norm"


def test_near_zero_vector():
    # 近零特征（范数<eps）且无框 → 丢弃
    r = evaluate_vision([], feature_norm=1e-9)
    assert r["qualified"] is False
