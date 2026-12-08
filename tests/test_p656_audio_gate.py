# -*- coding: utf-8 -*-
"""[P656] 非语音声学特征内容门单测（规则T：不用绝对路径）。"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from common.L4_0_engines.training.whole_brain.content_data_gate import evaluate_audio


def test_acoustic_tone_qualified():
    # 受控音调 rms≈0.212 → 合格（ok_acoustic）
    r = evaluate_audio({"rms": 0.212, "zcr": 0.11, "centroid": 440.0})
    assert r["qualified"] is True
    assert r["reason"] == "ok_acoustic"
    assert "auditory_rms" in r["sample"]


def test_silent_frame_dropped():
    # 全零静音 → 丢弃
    r = evaluate_audio({"rms": 0.0, "zcr": 0.0, "centroid": 0.0})
    assert r["qualified"] is False
    assert r["reason"] == "silent_frame"


def test_near_silence_dropped():
    # 近零帧 rms=1e-6 远低于阈值 0.001 → 丢弃
    r = evaluate_audio({"rms": 1e-6})
    assert r["qualified"] is False
    assert r["reason"] == "silent_frame"


def test_rms_keyword_only_backward_compat():
    # 兼容仅传 rms 关键字（features 缺省路径）
    r = evaluate_audio(rms=0.1)
    assert r["qualified"] is True
    assert r["reason"] == "ok_acoustic"
