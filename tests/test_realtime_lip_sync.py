# -*- coding: utf-8 -*-
"""实时中文口型 → VRM morph 桥回归（断点 b 补齐，2026-12-01）。

覆盖：
  1. 中文 → 拼音 → 非静默 viseme（复用既有 mapper 规则）
  2. 音频 RMS 包络能量确实缩放 jaw_open
  3. LipMotionRuntimeState 时间对齐与句尾衰减
  4. morph 桥只返回合法 morph 名且遵循配置
  5. pypinyin 缺失时 L8 软失败（不崩，降级 a-z 兜底）

隔离：无麦克风/声卡依赖；wav 在内存用 numpy 造信号写入临时目录。
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from common.L4_1_models.cognitive.digital.human.lip.sync.envelope import (  # noqa: E402
    RmsEnvelopeExtractor,
)
from common.L4_1_models.cognitive.digital.human.lip.sync.pinyin_viseme import (  # noqa: E402
    PinyinVisemeAdapter,
)
from common.L4_1_models.cognitive.digital.human.lip.sync.runtime_state import (  # noqa: E402
    LipMotionRuntimeState,
)
from common.L5_2_services.avatar_shell.mouth_morph_bridge import (  # noqa: E402
    LEGAL_MOUTH_MORPHS,
    MouthMorphAssembler,
)

SR = 16000


def _write_wav(path, signal: np.ndarray, sr: int = SR) -> str:
    import soundfile as sf

    sf.write(str(path), signal.astype(np.float32), sr)
    return str(path)


def _voiced(duration_s: float = 0.3, amplitude: float = 0.8) -> np.ndarray:
    t = np.arange(int(SR * duration_s)) / SR
    return amplitude * np.sin(2 * np.pi * 220 * t)


def _silence(duration_s: float = 0.3) -> np.ndarray:
    return np.zeros(int(SR * duration_s), dtype=np.float32)


# ── 1. 中文 → 拼音 → 非静默 viseme ──


def test_chinese_to_non_silent_viseme():
    adapter = PinyinVisemeAdapter()
    pinyin = adapter.text_to_pinyin("你好世界，天道系统")
    assert pinyin, "拼音不应为空"
    assert all(s.isascii() and s.isalpha() for s in pinyin)

    frames = adapter.text_to_viseme_frames("你好世界")
    assert frames, "应生成 viseme 帧"
    assert adapter.has_speech_viseme(frames), "中文句子必须得到非静默口型"

    channels = np.array([[f.jaw_open, f.lip_round, f.lip_width, f.tongue] for f in frames])
    assert channels[:, 0].max() > 0.06


# ── 2. 包络能量缩放 jaw_open ──


def test_envelope_energy_scales_jaw(tmp_path):
    extractor = RmsEnvelopeExtractor(jaw_floor=0.05, jaw_gain=1.6)

    loud = _write_wav(tmp_path / "loud.wav", _voiced(0.3, 0.9))
    quiet = _write_wav(tmp_path / "quiet.wav", _silence(0.3))

    env_loud = extractor.load(loud)
    env_quiet = extractor.load(quiet)
    assert env_loud.available
    assert env_loud.rms

    energy_loud = extractor.energy_at(env_loud, 100.0)
    energy_quiet = extractor.energy_at(env_quiet, 100.0)
    assert energy_loud > energy_quiet

    jaw_loud = extractor.modulate_jaw(0.85, energy_loud)
    jaw_quiet = extractor.modulate_jaw(0.85, energy_quiet)
    assert jaw_loud > jaw_quiet
    # 静默时回落到下限附近
    assert abs(jaw_quiet - 0.05) < 1e-6
    assert 0.0 <= jaw_loud <= 1.0


def test_envelope_missing_wav_is_silent_l8():
    extractor = RmsEnvelopeExtractor()
    env = extractor.load(None)
    assert not env.available
    assert extractor.energy_at(env, 0.0) == 0.0


# ── 3. 运行态时间对齐与衰减 ──


def test_state_time_alignment_and_decay(tmp_path):
    adapter = PinyinVisemeAdapter()
    frames = adapter.text_to_viseme_frames("你好世界")
    extractor = RmsEnvelopeExtractor()
    wav = _write_wav(tmp_path / "align.wav", _voiced(0.5))
    env = extractor.load(wav)

    state = LipMotionRuntimeState(extractor=extractor, rest_jaw=0.05, decay_ms=150.0)
    state.begin(frames, env, start_ms=0.0)
    assert state.is_active()

    # 句内时刻：取到某个非休息通道
    mid = state.channels_at(50.0)
    assert 0.0 <= mid["jaw_open"] <= 1.0
    assert "vowel" in mid

    # 超出句尾足够久：衰减到休息态，副通道趋零
    total_ms = frames[-1].timestamp_ms + frames[-1].duration_ms
    rest = state.channels_at(total_ms + 1000.0)
    assert abs(rest["jaw_open"] - 0.05) < 1e-3
    assert abs(rest["lip_round"]) < 1e-3
    assert abs(rest["lip_width"]) < 1e-3
    assert abs(rest["tongue"]) < 1e-3


def test_state_stop_resets_to_rest():
    adapter = PinyinVisemeAdapter()
    frames = adapter.text_to_viseme_frames("测试")
    state = LipMotionRuntimeState()
    state.begin(frames, state._extractor.load(None))
    state.stop()
    assert not state.is_active()
    channels = state.channels_at(0.0)
    assert abs(channels["jaw_open"] - 0.05) < 1e-6
    assert channels["vowel"] is None


# ── 4. morph 桥：合法名 + 遵循配置 ──


def test_bridge_outputs_only_legal_morphs():
    bridge = MouthMorphAssembler({})
    channels = {"jaw_open": 0.9, "lip_round": 0.2, "lip_width": 0.1, "tongue": 0.3, "vowel": "A"}
    morphs = bridge.assemble(channels)
    assert morphs
    for name, weight in morphs.items():
        assert name in LEGAL_MOUTH_MORPHS
        assert 0.0 <= weight <= 1.0


def test_bridge_silence_uses_configured_neutral():
    cfg = {"silence_morph": "Fcl_MTH_Neutral"}
    bridge = MouthMorphAssembler(cfg)
    rest = bridge.assemble({"jaw_open": 0.05, "lip_round": 0.0, "lip_width": 0.0, "tongue": 0.0})
    assert rest == {"Fcl_MTH_Neutral": 1.0}


def test_bridge_drops_illegal_configured_morph():
    cfg = {
        "channel_morphs": {
            "large": {"morph": "Fcl_EYE_Spread", "max_weight": 1.0},
        },
        "thresholds": {"jaw_large": 0.5, "jaw_close": 0.08},
    }
    bridge = MouthMorphAssembler(cfg)
    morphs = bridge.assemble({"jaw_open": 0.9, "lip_round": 0.0, "lip_width": 0.0, "tongue": 0.0})
    # 配置的非法 morph 被丢弃；不得出现白名单外名称
    assert all(name in LEGAL_MOUTH_MORPHS for name in morphs)


def test_bridge_vowel_morph_follows_config():
    cfg = {"vowel_morphs": {"A": "Fcl_MTH_A"}}
    bridge = MouthMorphAssembler(cfg)
    channels = {"jaw_open": 0.7, "lip_round": 0.0, "lip_width": 0.0, "tongue": 0.0}
    morphs = bridge.assemble(channels, vowel="A")
    assert "Fcl_MTH_A" in morphs


# ── 5. pypinyin 缺失 L8 软失败 ──


def test_pinyin_missing_fallback_l8():
    adapter = PinyinVisemeAdapter()
    # 模拟依赖缺失：强制不可用并走兜底分支
    adapter._pinyin_mod = None
    adapter.pinyin_available = False
    fallback = adapter.text_to_pinyin("你好abc")
    # 兜底只保留 a-z；中文被丢弃且不抛异常
    assert fallback == ["a", "b", "c"]


# ── 端到端编排服务（轻量，不起声卡）──


def test_service_begin_poll_stop(tmp_path):
    from common.L5_2_services.avatar_shell.realtime_lip_sync_service import (
        RealtimeLipSyncService,
    )

    service = RealtimeLipSyncService(config={"enabled": True})
    wav = _write_wav(tmp_path / "speak.wav", _voiced(0.3, 0.8))
    service.begin_sentence("你好，天道系统", wav_path=wav, start_ms=0.0)

    morphs = service.current_morphs(now_ms=50.0)
    assert all(name in LEGAL_MOUTH_MORPHS for name in morphs)

    service.stop()
    rest = service.current_morphs()
    assert rest == {"Fcl_MTH_Neutral": 1.0}


def test_service_disabled_returns_rest():
    from common.L5_2_services.avatar_shell.realtime_lip_sync_service import (
        RealtimeLipSyncService,
    )

    service = RealtimeLipSyncService(config={"enabled": False})
    service.begin_sentence("测试", wav_path=None)
    channels = service.current_channels()
    assert abs(channels["jaw_open"] - 0.05) < 1e-6
