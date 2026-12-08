# -*- coding: utf-8 -*-
"""[P439 O3/O4 路径1] STT 文本字音规范化 测试

覆盖：AudioEngineConfig 新字段默认值（默认关零侵入）、normalize_stt_text
多音字按场景定音 + 带调标注 + 结构化返回、空文本回退 None。
运行：pytest tests/common/test_stt_normalize.py -v
"""
import types

import pytest

from common.L4_0_engines.audio.audio_types import AudioEngineConfig
from common.L4_0_engines.audio.unified_audio_engine import UnifiedAudioEngine

OFFICE_TEXT = "这个方案很行，文件还得交"


def _engine(scene: str = "chat"):
    """轻量构造：绑定方法到带 config 的 stub，避免完整引擎初始化"""
    cfg = AudioEngineConfig()
    cfg.stt_scene = scene
    stub = types.SimpleNamespace(config=cfg)
    return UnifiedAudioEngine, stub


class TestConfigFields:
    """配置开关：默认关闭、零侵入"""

    def test_defaults(self):
        cfg = AudioEngineConfig()
        assert cfg.stt_pinyin_normalize is False
        assert cfg.stt_scene == "chat"


class TestNormalizeSttText:
    def test_office_polyphone(self):
        cls, stub = _engine("office")
        result = cls.normalize_stt_text(stub, OFFICE_TEXT)
        assert result is not None
        assert result["scene"] == "office"
        chars = {p["char"]: p["readings"] for p in result["polyphone"]}
        assert "行" in chars and chars["行"][0]["tone"] == "háng"
        assert "还" in chars and chars["还"][0]["tone"] == "huán"

    def test_structure(self):
        cls, stub = _engine("chat")
        result = cls.normalize_stt_text(stub, "你好")
        assert set(result.keys()) == {"text", "scene", "tones", "polyphone", "norm"}
        assert result["text"] == "你好"
        # [P439 O4] 词级场景命中优先：整词一条，tone 为配置的 Unicode 带调
        assert result["tones"][0]["tone"] == "nǐ hǎo"
        assert result["norm"] == "nǐ hǎo"

    def test_empty_text_returns_none(self):
        cls, stub = _engine("chat")
        assert cls.normalize_stt_text(stub, "") is None
        assert cls.normalize_stt_text(stub, None) is None

    def test_tone_annotation_unchanged_main_text(self):
        cls, stub = _engine("chat")
        result = cls.normalize_stt_text(stub, "你好")
        assert result["text"] == "你好"  # 旁路：不改主文本
