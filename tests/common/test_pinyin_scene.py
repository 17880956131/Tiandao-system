# -*- coding: utf-8 -*-
"""[P439 O3/O4] 场景条件化拼音/缩写消歧 + 带调标注 测试

覆盖：缩写场景消歧（bhys 聊天/办公双义）、多音字按场景定音、
带调标注结构、场景词典加载。运行：pytest tests/common/test_pinyin_scene.py -v
"""
import pytest

from common.L4_0_engines.language.pinyin import (
    abbreviate_to_full,
    annotate_tone,
    get_scene_dict,
    resolve_polyphone,
)


class TestSceneAbbreviation:
    """缩写场景消歧：同一缩写不同场景 → 不同候选"""

    def test_bhys_chat(self):
        cands = abbreviate_to_full("bhys", scene="chat")
        assert cands and cands[0][0] == "不好意思"

    def test_bhys_office(self):
        cands = abbreviate_to_full("bhys", scene="office")
        assert cands and cands[0][0] == "备份预算"

    def test_scene_dict_structure(self):
        d = get_scene_dict()
        assert "scenes" in d and "polyphone" in d
        scenes = d["scenes"]
        assert {"chat", "office", "study"} <= set(scenes.keys())


class TestPolyphoneByScene:
    """多音字按场景定音"""

    def test_xing_office_is_hang(self):
        readings = resolve_polyphone("行", scene="office")
        assert readings and readings[0]["tone"] == "háng"

    def test_huan_office_is_huan(self):
        readings = resolve_polyphone("还", scene="office")
        assert readings and readings[0]["tone"] == "huán"

    def test_no_reading_for_plain_char(self):
        readings = resolve_polyphone("你", scene="chat")
        assert readings == []


class TestToneAnnotation:
    """带调标注结构（[P439 O4] 词级场景命中优先 → 整词一条；非场景词逐字回退）"""

    def test_annotate_hello_word_level(self):
        # 场景词典整词命中：返回整词一条（配置 tone 直接上屏）
        tones = annotate_tone("你好", scene="chat")
        assert len(tones) == 1
        assert tones[0]["char"] == "你好"
        assert tones[0]["tone"] == "nǐ hǎo"
        assert tones[0]["source"] == "scene"

    def test_annotate_char_level(self):
        # 非场景词逐字回退字典（分离式：base + 声调符号；拼音表未覆盖的字 tone 为空）
        tones = annotate_tone("天大", scene="chat")
        assert len(tones) == 2
        assert tones[0]["char"] == "天"
        assert tones[0]["tone"] == "tianˉ"
        assert tones[0]["source"] == "dict"
        assert tones[1]["char"] == "大"
        assert tones[1]["tone"] == "daˋ"

    def test_annotate_structure(self):
        tones = annotate_tone("测试", scene="office")
        assert len(tones) == 2
        assert all("char" in t and "tone" in t and "source" in t for t in tones)
