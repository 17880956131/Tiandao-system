# -*- coding: utf-8 -*-
"""TTS 端点的音素级口型 / 自我音色 / 暖声链路回归（2026-08-15 added）。

覆盖：
  V1  /api/voice/tts 默认 → audio/wav + X-TTS-Emotion 头；空文本 → 400
  V2  /api/voice/tts?viseme=1 → JSON {audio_b64(RIFF wav), visemes, emotion}
  V3  viseme 时间轴在链路中保留并随音频长度缩放
隔离：monkeypatch piper 合成（返回合成波形+viseme）+ 关闭 情感/音色/暖声（L8 零影响），
避免真实 TTS 限流与认知态读取；仅验证端点格式化/同步逻辑。
"""
import base64

import numpy as np
import pytest


def _fake_audio():
    """0.2s @16k 220Hz 正弦（float32，[-1,1]）"""
    t = np.arange(3200) / 16000.0
    return (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _fake_visemes():
    return [{"t": 0.0, "sy": 0.22, "sx": 1.0}, {"t": 0.1, "sy": 0.9, "sx": 0.5}]


@pytest.fixture()
def tts_client(monkeypatch):
    """隔离的 chat TTS test_client（mock piper + 关闭 DSP）"""
    import common.L4_0_engines.cognitive.third_party_tts as tts_mod
    import common.L4_0_engines.cognitive.self_voice_identity as svi
    import common.L4_0_engines.cognitive.acoustic_loopback as al
    monkeypatch.setattr(tts_mod, "piper_synthesize", lambda text, _f=_fake_audio: _f())
    monkeypatch.setattr(tts_mod, "piper_synthesize_visemes",
                        lambda text, _a=_fake_audio, _v=_fake_visemes: (_a(), _v()))
    monkeypatch.setenv("TIANDAO_TTS_EMOTION", "0")
    monkeypatch.setattr(svi, "_load_config", lambda: {})          # 音色关闭 → 恒等
    monkeypatch.setattr(al, "_load_emotion_warmth_config", lambda: {})  # 暖声关闭 → 跳过
    import common.L5_2_services.api.servers.chat as chat
    return chat.app.test_client()


# ── V1: 默认 audio/wav + 头 + 空文本 400 ──

def test_tts_wav_default(tts_client):
    """V1: 默认 /api/voice/tts → audio/wav + X-TTS-Emotion；空文本 400"""
    c = tts_client
    r = c.post("/api/voice/tts", json={"text": "你好"})
    assert r.status_code == 200
    assert r.headers["Content-Type"].startswith("audio/wav")
    assert r.data[:4] == b"RIFF"
    assert r.headers.get("X-TTS-Emotion") in ("neutral", "fatigued", "happy", "calm")

    assert c.post("/api/voice/tts", json={"text": ""}).status_code == 400


# ── V2: viseme=1 → JSON ──

def test_tts_viseme_json(tts_client):
    """V2: /api/voice/tts?viseme=1 → JSON（audio_b64 是 RIFF wav + visemes + emotion）"""
    c = tts_client
    r = c.post("/api/voice/tts?viseme=1", json={"text": "你好"})
    assert r.status_code == 200
    j = r.get_json()
    assert j["ok"] is True
    raw = base64.b64decode(j["audio_b64"])
    assert raw[:4] == b"RIFF"
    assert j["sample_rate"] == 16000
    assert len(j["visemes"]) == 2
    assert j["visemes"][0]["t"] == 0.0
    assert j["visemes"][0]["sy"] == 0.22  # BOS 闭合
    assert "emotion" in j


# ── V3: viseme 时间随音频长度缩放（音色/情感关闭 → ratio≈1 保留）──

def test_tts_viseme_length_scale(tts_client):
    """V3: DSP 关闭时 ratio≈1，viseme 时间轴原样保留（新增音色/暖声不影响缩放正确性）"""
    c = tts_client
    r = c.post("/api/voice/tts?viseme=1", json={"text": "你好"})
    j = r.get_json()
    raw = base64.b64decode(j["audio_b64"])
    data_samples = (len(raw) - 44) // 2
    dur = data_samples / 16000.0
    # 视eme 末项 t=0.1 应 < 时长（音频 0.2s），且时间戳单调
    ts = [v["t"] for v in j["visemes"]]
    assert ts == sorted(ts)
    assert ts[-1] < dur  # 0.1 < 0.2
