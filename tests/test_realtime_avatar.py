# -*- coding: utf-8 -*-
"""L5 实时数字人闭环装配测试（断点 c，2026-12-01）。

隔离约束：不依赖真实麦克风 / 扬声器 / GL 上下文；STT、think、窗口部件均用
替身注入。offscreen 平台跑 Qt；wav 在内存造信号写临时目录。

覆盖：
  1. 装配：注入替身 thinker/lip/loop/window，build→start→interrupt→shutdown 闭环
  2. L8：缺配置不崩，measure_think 返回回答与延迟
  3. TTS 子类化：合成记句、播放起点喂口型；说话期 morph 非中性，休息态 Neutral
  4. 轮询合并：基础眼态保留，基础嘴部键被口型 morph 覆盖（嘴部以口型为准）
  5. 键盘打断：停 TTS + 复位口型 + 回声门回 listening
  6. 真实口型服务：说话期非中性，stop 后回休息态
"""

import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from common.L4_0_engines.cognitive.streaming_voice_loop import StreamingTTS  # noqa: E402
from common.L5_2_services.avatar_shell.mouth_morph_bridge import LEGAL_MOUTH_MORPHS  # noqa: E402
from common.L5_2_services.avatar_shell.realtime_lip_sync_service import (  # noqa: E402
    RealtimeLipSyncService,
)
from common.L5_2_services.realtime_avatar.assembly import (  # noqa: E402
    LipSyncTTS,
    RealtimeAvatarRuntime,
    RealtimeAvatarWindow,
    RealtimeVoiceLoop,
)

SR = 16000


# ── 替身 ──────────────────────────────────────────────────────────────


class _FakeThinker:
    def __init__(self) -> None:
        self.calls: list = []

    def think(self, text: str) -> str:
        self.calls.append(text)
        return "这是一条测试回复"

    def preheat(self) -> bool:
        return True

    def is_available(self) -> bool:
        return True


class _FakeLip:
    def __init__(self, morphs=None) -> None:
        self.morphs = morphs or {}
        self.stopped = 0
        self.begins: list = []

    def begin_sentence(self, text, wav_path=None, start_ms=0.0) -> None:
        self.begins.append((text, wav_path, start_ms))

    def current_morphs(self, now_ms=None) -> dict:
        return dict(self.morphs)

    def stop(self) -> None:
        self.stopped += 1

    def is_active(self) -> bool:
        return bool(self.begins)


class _FakeSTT:
    def __init__(self) -> None:
        self.echo = None

    def set_echo_active(self, value: bool) -> None:
        self.echo = value


class _FakeTTS:
    def __init__(self) -> None:
        self.stopped = 0

    def stop(self) -> None:
        self.stopped += 1


class _FakeLoop:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self.interrupted = 0

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def interrupt(self) -> None:
        self.interrupted += 1


class _FakeWidget:
    def __init__(self) -> None:
        self.weights = None
        self.color = None
        self.path = None

    def update_render_params(self, weights, color) -> None:
        self.weights = weights
        self.color = color

    def capture_screenshot(self, filepath: str) -> bool:
        self.path = filepath
        return True


class _FakeWindow:
    def __init__(self) -> None:
        self.shown = False
        self.gl_widget = _FakeWidget()

    def show(self) -> None:
        self.shown = True

    def run(self) -> int:
        return 0


def _write_wav(path, signal: np.ndarray, sr: int = SR) -> str:
    import soundfile as sf

    sf.write(str(path), signal.astype(np.float32), sr)
    return str(path)


def _voiced(duration_s: float = 0.3, amplitude: float = 0.8) -> np.ndarray:
    t = np.arange(int(SR * duration_s)) / SR
    return amplitude * np.sin(2 * np.pi * 220 * t)


# ── 1. 装配闭环（替身注入）───────────────────────────────────────────────


def test_runtime_assembles_and_wires_fakes():
    thinker = _FakeThinker()
    lip = _FakeLip()
    loop = _FakeLoop()
    window = _FakeWindow()

    runtime = RealtimeAvatarRuntime(
        config={"startup": {}, "voice_loop": {}},
        thinker=thinker,
        lip_service=lip,
        voice_loop=loop,
        window=window,
    )
    runtime.build()
    runtime.start()

    assert loop.started is True
    assert window.shown is True

    runtime.interrupt()
    assert loop.interrupted == 1

    runtime.shutdown()
    assert loop.stopped is True
    assert lip.stopped >= 1


# ── 2. L8：缺配置不崩，think 观测可用 ────────────────────────────────────


def test_l8_missing_config_does_not_crash():
    thinker = _FakeThinker()
    runtime = RealtimeAvatarRuntime(
        config={},
        thinker=thinker,
        lip_service=_FakeLip(),
        voice_loop=_FakeLoop(),
        window=_FakeWindow(),
    )
    runtime.build()
    runtime.start()

    result = runtime.measure_think("你好")
    assert result["answer"] == "这是一条测试回复"
    assert isinstance(result["latency_ms"], float)
    assert result["latency_ms"] >= 0.0


# ── 3. TTS 子类化：记句 + 起点喂口型 ────────────────────────────────────


def test_tts_records_sentence_and_feeds_lip(tmp_path, monkeypatch):
    # 默认构造自动加载 realtime_lip_sync.yaml 桥规则（与生产一致）
    lip = RealtimeLipSyncService()
    tts = object.__new__(LipSyncTTS)
    tts._lip = lip
    tts._current_sentence = ""

    wav = _write_wav(tmp_path / "speak.wav", _voiced(0.3, 0.8))

    monkeypatch.setattr(StreamingTTS, "_synthesize_wav", lambda self, s: wav)
    monkeypatch.setattr(StreamingTTS, "_play_wav", lambda self, p: True)

    out = tts._synthesize_wav("你好天道系统")
    assert out == wav
    assert tts._current_sentence == "你好天道系统"

    played: list = []
    monkeypatch.setattr(StreamingTTS, "_play_wav", lambda self, p: played.append(p) or True)
    tts._play_wav(wav)

    assert played == [wav]
    assert lip.is_active()

    # 与生产同一 monotonic 时间基准轮询（begin 的 start_ms 即该基准）
    now_ms = time.monotonic() * 1000.0
    morphs = lip.current_morphs(now_ms=now_ms)
    assert morphs != {"Fcl_MTH_Neutral": 1.0}
    lip.stop()
    assert lip.current_morphs() == {"Fcl_MTH_Neutral": 1.0}


# ── 4. 轮询合并：嘴部以口型为准，眼态基础 morph 保留 ─────────────────────


def test_poll_merge_mouth_authoritative():
    window = object.__new__(RealtimeAvatarWindow)
    window._lip = _FakeLip({"Fcl_MTH_A": 0.7})
    window.ident = SimpleNamespace(to_dict=lambda: {})
    window.mapper = SimpleNamespace(
        to_morph_weights=lambda s: {"Fcl_MTH_Large": 0.6, "Fcl_EYE_Spread": 0.5},
        to_material_color=lambda s: (0.7, 0.7, 0.7),
    )
    window.gl_widget = _FakeWidget()
    window._current_snap = {}

    window._poll_params()
    weights = window.gl_widget.weights

    assert weights.get("Fcl_EYE_Spread") == 0.5
    assert "Fcl_MTH_Large" not in weights
    assert weights.get("Fcl_MTH_A") == 0.7


# ── 5. 键盘打断复位 ─────────────────────────────────────────────────────


def test_interrupt_resets_echo_and_state():
    loop = object.__new__(RealtimeVoiceLoop)
    loop._lip = _FakeLip()
    loop.stt = _FakeSTT()
    loop.tts = _FakeTTS()
    loop._state = "speaking"
    loop.on_state_change = None

    loop.interrupt()

    assert loop.tts.stopped == 1
    assert loop._lip.stopped == 1
    assert loop.stt.echo is False
    assert loop._state == "listening"


# ── 6. 真实口型服务：说话期非中性，休息态 Neutral ─────────────────────────


def test_real_lip_speaking_non_neutral_then_rest(tmp_path):
    service = RealtimeLipSyncService()
    wav = _write_wav(tmp_path / "align.wav", _voiced(0.3, 0.8))

    service.begin_sentence("你好，天道系统", wav_path=wav, start_ms=0.0)
    mid = service.current_morphs(now_ms=50.0)

    assert mid
    for name in mid:
        assert name in LEGAL_MOUTH_MORPHS
    assert mid != {"Fcl_MTH_Neutral": 1.0}

    service.stop()
    assert service.current_morphs() == {"Fcl_MTH_Neutral": 1.0}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
