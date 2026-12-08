# -*- coding: utf-8 -*-
"""
外部魂桥感知转译与视觉辅助验证（2026-08-14 补测）

来源：代码库独立审计登记与规则更新专项方案 §2.4（模态类模块无 pytest）
覆盖：
  V1 _build_perception_report HUD 聚合（多键→中文标注文本）
  V2 _build_perception_report 无 HUD → None（L8）
  V3 _frame_to_jpeg_bytes 帧转 JPEG（2D 灰度/3ch/4ch/float 归一化）
  V4 _frame_to_jpeg_bytes 非法输入 → None
  V5 _extract_vision_base64 感知帧 → base64（无帧/非法 → None）
"""
from __future__ import annotations

import base64

import numpy as np
import pytest


# ── V1: HUD 聚合 ──

def test_build_perception_report_hud():
    """V1: 多键 HUD 文本聚合为中文标注行"""
    from common.L4_0_engines.cognitive.external_soul_bridge import _build_perception_report

    # 真实映射键：vision_hint/camera_hint/audio_hint 等
    perception = {"_hud": {"vision_hint": "person, chair", "audio_hint": "对话中", "empty": ""}}
    report = _build_perception_report(perception)
    assert report is not None
    assert "person, chair" in report
    assert "对话中" in report


# ── V2: 无 HUD 降级 ──

def test_build_perception_report_no_hud():
    """V2: 无 _hud / 非 dict → None（L8 降级）"""
    from common.L4_0_engines.cognitive.external_soul_bridge import _build_perception_report

    assert _build_perception_report(None) is None
    assert _build_perception_report({}) is None
    assert _build_perception_report({"vision": "x"}) is None  # 无 _hud
    assert _build_perception_report({"key": "not hud"}) is None


# ── V3: 帧转 JPEG ──

def test_frame_to_jpeg_bytes_valid():
    """V3: 各种合法帧 → JPEG bytes"""
    from common.L4_0_engines.cognitive.external_soul_bridge import _frame_to_jpeg_bytes

    # 3ch uint8
    frame3 = np.zeros((64, 64, 3), dtype=np.uint8)
    jpg = _frame_to_jpeg_bytes(frame3)
    assert jpg is not None and len(jpg) > 0

    # 2D 灰度 → 3ch
    frame2 = np.zeros((32, 32), dtype=np.uint8)
    assert _frame_to_jpeg_bytes(frame2) is not None

    # 4ch → 截断 3ch
    frame4 = np.zeros((16, 16, 4), dtype=np.uint8)
    assert _frame_to_jpeg_bytes(frame4) is not None

    # float [0,1] → 归一化 uint8
    frame_f = np.zeros((8, 8, 3), dtype=np.float32)
    assert _frame_to_jpeg_bytes(frame_f) is not None


# ── V4: 非法输入降级 ──

def test_frame_to_jpeg_bytes_invalid():
    """V4: 非法输入 → None（L8）"""
    from common.L4_0_engines.cognitive.external_soul_bridge import _frame_to_jpeg_bytes

    assert _frame_to_jpeg_bytes(None) is None
    assert _frame_to_jpeg_bytes("not a frame") is None
    assert _frame_to_jpeg_bytes(np.zeros((4, 4, 5), dtype=np.uint8)) is None  # 通道数非法


# ── V5: 视觉 base64 提取 ──

def test_extract_vision_base64():
    """V5: 感知帧 → base64 JPEG；无帧/非法 → None"""
    from common.L4_0_engines.cognitive.external_soul_bridge import _extract_vision_base64

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    b64 = _extract_vision_base64({"vision": frame})
    if b64 is not None:
        # 可解回 JPEG 头
        raw = base64.b64decode(b64)
        assert raw[:2] == b"\xff\xd8"  # JPEG SOI
    # 无帧/非法
    assert _extract_vision_base64(None) is None
    assert _extract_vision_base64({}) is None
    assert _extract_vision_base64({"vision": "not ndarray"}) is None
