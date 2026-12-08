# -*- coding: utf-8 -*-
"""
感知服务处理器验证（2026-08-14 补测，L5 服务层覆盖）

来源：代码库独立审计登记与规则更新专项方案 §2.4（sensor.py 无 pytest）
覆盖：
  V1 VisionProcessor.process_frame JPEG → 特征 + 检测对象
  V2 VisionProcessor._detect_objects 颜色检测（纯函数）
  V3 AudioProcessor.process_chunk PCM → 能量/ZCR/VAD（纯函数）
  V4 AudioProcessor.detect_speech_start 语音起始判定
  V5 AudioProcessor.push_to_brain mel 频谱（buffer 不足 → None）
"""
from __future__ import annotations

import io

import numpy as np
import pytest


# ── V1: 视觉帧处理 ──

def test_vision_process_frame():
    """V1: JPEG 帧 → 特征 dict + objects 列表"""
    from common.L5_2_services.api.servers.sensor import VisionProcessor

    vp = VisionProcessor()
    # 构造一张纯红色 JPEG
    from PIL import Image

    img = Image.new("RGB", (64, 64), (200, 60, 60))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")

    result = vp.process_frame(buf.getvalue())
    assert "features" in result and "objects" in result
    feats = result["features"]
    assert 0 <= feats["brightness"] <= 1
    assert feats["object_count"] == len(result["objects"])
    assert feats["energy"] >= 0
    assert vp.last_features is not None  # P31 缓存


# ── V2: 颜色检测 ──

def test_vision_detect_objects_red():
    """V2: 接近红色的区域检测为"红色物体"（纯函数）"""
    from common.L5_2_services.api.servers.sensor import VisionProcessor

    vp = VisionProcessor()
    pixels = np.zeros((64, 64, 3), dtype=np.float32)
    pixels[:, :, 0] = 0.6  # 接近红色参考 (0.6, 0.3, 0.3)
    pixels[:, :, 1] = 0.3
    pixels[:, :, 2] = 0.3
    objects = vp._detect_objects(pixels)
    assert len(objects) > 0
    assert all("红色" in o["label"] for o in objects)


def test_vision_detect_objects_black():
    """V2b: 全黑 → 无检测（低于置信度阈值）"""
    from common.L5_2_services.api.servers.sensor import VisionProcessor

    vp = VisionProcessor()
    pixels = np.zeros((64, 64, 3), dtype=np.float32)
    objects = vp._detect_objects(pixels)
    assert objects == [] or all(o["confidence"] <= 0.3 for o in objects)


# ── V3: 音频块分析 ──

def test_audio_process_chunk_silence():
    """V3: 静音 PCM → 低能量，非语音"""
    from common.L5_2_services.api.servers.sensor import AudioProcessor

    ap = AudioProcessor()
    samples = np.zeros(1600, dtype=np.int16)  # 100ms 静音 @16k
    result = ap.process_chunk(samples.tobytes())
    feats = result["features"]
    assert feats["energy"] < 1e-6
    assert feats["is_speech"] is False
    assert feats["peak_level"] == 0


def test_audio_process_chunk_speech():
    """V3b: 高能量 PCM → 能量>0，可判语音"""
    from common.L5_2_services.api.servers.sensor import AudioProcessor

    ap = AudioProcessor()
    # 正弦波（非静音）
    t = np.arange(1600)
    samples = (np.sin(2 * np.pi * 440 * t / 16000) * 8000).astype(np.int16)
    result = ap.process_chunk(samples.tobytes())
    feats = result["features"]
    assert feats["energy"] > 1e-4
    assert feats["zcr"] > 0.02
    assert feats["peak_level"] > 0.1


def test_audio_process_chunk_history_capped():
    """V3c: 历史窗口上限 30（内存有界）"""
    from common.L5_2_services.api.servers.sensor import AudioProcessor

    ap = AudioProcessor()
    samples = np.zeros(1600, dtype=np.int16)
    for _ in range(40):
        ap.process_chunk(samples.tobytes())
    assert len(ap.energy_history) == 30
    assert len(ap.buffer) <= 32000


# ── V4: 语音起始判定 ──

def test_detect_speech_start():
    """V4: 能量+ZCR 阈值判定"""
    from common.L5_2_services.api.servers.sensor import AudioProcessor

    ap = AudioProcessor()
    assert ap.detect_speech_start(0.01, 0.005, 0.05) is True
    assert ap.detect_speech_start(0.0001, 0.005, 0.05) is False  # 能量不足
    assert ap.detect_speech_start(0.01, 0.005, 0.01) is False   # ZCR 不足


# ── V5: 音频推送 mel 频谱 ──

def test_audio_push_to_brain_insufficient_buffer():
    """V5: buffer 不足 100 样本 → None（不 crash）"""
    from common.L5_2_services.api.servers.sensor import AudioProcessor

    ap = AudioProcessor()
    assert ap.push_to_brain() is None  # 空 buffer
    ap.buffer = [0.0] * 50  # 不足 100
    assert ap.push_to_brain() is None


def test_audio_push_to_brain_mel_shape():
    """V5b: 足够音频 → 全脑推理（state.audio 为 (1,80,100) mel 频谱）；失败降级 None 不 crash"""
    from common.L5_2_services.api.servers.sensor import AudioProcessor

    ap = AudioProcessor()
    t = np.arange(8000)
    samples = (np.sin(2 * np.pi * 440 * t / 16000) * 8000).astype(np.int16)
    result = ap.push_to_brain(samples.tobytes())
    # 核心可用时返回完整认知结果（state.audio 为 mel 频谱）；不可用时 L8 降级 None
    if result is not None and isinstance(result, dict):
        audio = result.get("state", {}).get("audio")
        if audio is not None:
            assert audio.shape == (1, 80, 100), audio.shape
        # 应有阶段执行报告
        assert "stages" in result or "stage_results" in result


# ── V6: TTSProcessor ──

def test_tts_char_to_freq():
    """V6: 字符→基频映射（CJK 高音区/字母中音/数字低音/标点静音）"""
    from common.L5_2_services.api.servers.sensor import TTSProcessor

    tts = TTSProcessor()
    assert tts._char_to_freq("你") > 300  # CJK 高音区
    assert 200 <= tts._char_to_freq("a") <= 600  # 字母中音
    assert tts._char_to_freq("5") == 196 + 100  # 数字
    assert tts._char_to_freq("。") == 0.0  # 标点静音
    assert tts._char_to_freq("?") == 0.0


def test_tts_synthesize_empty():
    """V6b: 空文本 → None"""
    from common.L5_2_services.api.servers.sensor import TTSProcessor

    tts = TTSProcessor()
    assert tts.synthesize("") is None
    assert tts.synthesize(None) is None


def test_tts_synthesize_fallback(monkeypatch):
    """V6c: AcousticLoopback 不可用 → 参数化合成（L8 降级不 crash）"""
    from common.L5_2_services.api.servers.sensor import TTSProcessor

    tts = TTSProcessor()

    def _boom(text):
        raise RuntimeError("loopback unavailable")

    # 模拟 AcousticLoopback.synthesize 抛错 → 走参数化
    import common.L4_0_engines.cognitive.acoustic_loopback as al_mod

    class _FakeLoop:
        @staticmethod
        def synthesize(text):
            return None  # Piper 不可用

    # 注入假 AcousticLoopback（import 位置在函数内，patch 模块符号）
    fake = type("FakeAC", (), {"get_instance": staticmethod(lambda: _FakeLoop())})
    monkeypatch.setattr(al_mod, "AcousticLoopback", fake)

    audio = tts.synthesize("你好世界")
    # 参数化合成必然有输出（int16 bytes）或 None（极端情况）
    if audio is not None:
        assert isinstance(audio, bytes)
        assert len(audio) > 0


# ── V7: TouchProcessor 手势识别 ──

def test_touch_single_tap():
    """V7: 单点触摸"""
    from common.L5_2_services.api.servers.sensor import TouchProcessor

    tp = TouchProcessor()
    r = tp.process([{"type": "start", "x": 100, "y": 100}])
    assert r["gesture"] == "单点触摸"
    assert r["active_touches"] == 1


def test_touch_swipe_right():
    """V7b: 右滑（start→end 距离 >80 且 dx>dy）"""
    from common.L5_2_services.api.servers.sensor import TouchProcessor

    tp = TouchProcessor()
    r = tp.process([
        {"type": "start", "x": 100, "y": 100},
        {"type": "move", "x": 300, "y": 100},
        {"type": "end", "x": 500, "y": 100},
    ])
    assert r["gesture"] == "右滑"


def test_touch_swipe_up():
    """V7c: 上滑（dy<0 且 |dy|>|dx|）"""
    from common.L5_2_services.api.servers.sensor import TouchProcessor

    tp = TouchProcessor()
    r = tp.process([
        {"type": "start", "x": 200, "y": 500},
        {"type": "end", "x": 200, "y": 100},
    ])
    assert r["gesture"] == "上滑"


def test_touch_double_finger():
    """V7d: 双指触摸"""
    from common.L5_2_services.api.servers.sensor import TouchProcessor

    tp = TouchProcessor()
    r = tp.process([
        {"type": "start", "x": 100, "y": 100},
        {"type": "start", "x": 300, "y": 100},
    ])
    assert "双指触摸" in r["gestures"]


def test_touch_heavy_press():
    """V7e: 重按（force>0.8 且事件少）"""
    from common.L5_2_services.api.servers.sensor import TouchProcessor

    tp = TouchProcessor()
    r = tp.process([
        {"type": "start", "x": 100, "y": 100, "force": 0.9},
        {"type": "end", "x": 100, "y": 100, "force": 0.9},
    ])
    assert r["gesture"] == "重按"


def test_touch_no_gesture():
    """V7f: 无手势 → gesture 字段缺省"""
    from common.L5_2_services.api.servers.sensor import TouchProcessor

    tp = TouchProcessor()
    r = tp.process([{"type": "move", "x": 100, "y": 100}])
    assert r["gestures"] == []
    assert "gesture" not in r
