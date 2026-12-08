# -*- coding: utf-8 -*-
"""[P439 脑区协调] 认知矩阵消费链路测试

验证：PinyinSceneEncoder / LiquidOovGenerator 注册进 CognitiveMatrixCore
后，矩阵 encode() 真实消费（脑区协调网打通）：
- pinyin 编码器：场景消歧语义特征（128 维非零、场景敏感、可复现）
- text 别名：语言模态自动注册 'text' 入口
- oov_liquid 编码器：液态生成向量被矩阵消费
- 未注册编码器：降级零向量（安全）

运行：pytest tests/common/test_matrix_consumers.py -v
"""
import pytest
import torch

from common.L4_0_engines.language.pinyin import PinyinSceneEncoder
from common.L4_1_models.liquid.oov_generator import LiquidOovGenerator
from common.L4_1_models.matrix.core import CognitiveMatrixCore

TEXT = "这个方案很行，文件还得交"


@pytest.fixture()
def core():
    c = CognitiveMatrixCore()
    c.register_encoder("pinyin", PinyinSceneEncoder(embed_dim=128), "language")
    c.register_encoder("text", PinyinSceneEncoder(embed_dim=128), "language")
    c.register_encoder("oov_liquid", LiquidOovGenerator(embed_dim=128), "language")
    return c


class TestPinyinEncoderConsumed:
    def test_encode_pinyin_nonzero(self, core):
        v = core.encode(TEXT, encoder_name="pinyin", scene="office")
        assert v.shape == torch.Size([128])
        assert bool(v.abs().sum() > 0)

    def test_scene_sensitive(self, core):
        vo = core.encode(TEXT, encoder_name="pinyin", scene="office")
        vc = core.encode(TEXT, encoder_name="pinyin", scene="chat")
        assert bool((vo - vc).abs().sum() > 0)

    def test_reproducible(self, core):
        v1 = core.encode(TEXT, encoder_name="pinyin", scene="office")
        v2 = core.encode(TEXT, encoder_name="pinyin", scene="office")
        assert torch.allclose(v1, v2, atol=1e-6)

    def test_text_alias_consumed(self, core):
        v = core.encode("你好", encoder_name="text")
        assert v.shape == torch.Size([128])
        assert bool(v.abs().sum() > 0)


class TestOovConsumed:
    def test_oov_generator_consumed(self, core):
        seed = torch.randn(128)
        v = core.encode(seed, encoder_name="oov_liquid")
        assert v.shape == torch.Size([128])
        assert bool(v.abs().sum() > 0)


class TestFallback:
    def test_unregistered_encoder_zero(self, core):
        v = core.encode("x", encoder_name="nonexistent")
        assert v.shape == torch.Size([128])
        assert bool(v.abs().sum() == 0)


class TestAnnotationEnhancement:
    """annotate_tone 字级场景定音增强（行→háng / 还→huán）"""

    def test_char_level_scene_tone(self):
        from common.L4_0_engines.language.pinyin import annotate_tone
        tones = annotate_tone(TEXT, scene="office")
        d = {t["char"]: t for t in tones}
        assert d["行"]["tone"] == "háng"
        assert d["还"]["tone"] == "huán"
        assert d["行"]["source"] == "scene"
