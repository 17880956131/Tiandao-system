# -*- coding: utf-8 -*-
"""[P439 O1 路径3] 推理期 OOV 词向量生成器（LiquidOovGenerator）测试

覆盖：配置加载启用、输出维度、语境调制生效、同输入复现性、
维度不匹配回退 None、禁用降级 None、重置。运行：
pytest tests/common/test_liquid_oov.py -v
"""
import pytest
import torch

from common.L4_1_models.liquid.oov_generator import LiquidOovGenerator

DIM = 128


@pytest.fixture()
def gen():
    g = LiquidOovGenerator(embed_dim=DIM)
    if not g.enabled:
        pytest.skip("model_liquid_oov 配置未启用")
    return g


@pytest.fixture()
def seed():
    return torch.randn(DIM)


@pytest.fixture()
def ctx():
    return torch.randn(DIM)


class TestEnabled:
    def test_config_loaded(self, gen):
        assert gen.enabled is True
        assert gen.liquid is not None

    def test_output_dim(self, gen, seed, ctx):
        assert gen.generate(seed).shape == torch.Size([DIM])
        assert gen.generate(seed, ctx).shape == torch.Size([DIM])

    def test_no_context_returns_seed(self, gen, seed):
        v = gen.generate(seed)
        assert torch.allclose(v, seed, atol=1e-6)


class TestContextModulation:
    def test_context_changes_output(self, gen, seed, ctx):
        v_noctx = gen.generate(seed)
        v_ctx = gen.generate(seed, ctx)
        assert (v_noctx - v_ctx).abs().max().item() > 0

    def test_modulation_is_small_tweak(self, gen, seed, ctx):
        """语境调制是微调非重构（P435 定位：推理期辅助）"""
        v_ctx = gen.generate(seed, ctx)
        rel = (v_ctx - seed).norm().item() / seed.norm().item()
        assert rel < 0.5


class TestRobustness:
    def test_reproducible(self, gen, seed, ctx):
        v1 = gen.generate(seed, ctx)
        v2 = gen.generate(seed, ctx)
        assert torch.allclose(v1, v2, atol=1e-6)

    def test_dim_mismatch_returns_none(self, gen):
        assert gen.generate(torch.randn(64)) is None

    def test_disabled_returns_none(self, seed, ctx):
        g = LiquidOovGenerator(embed_dim=DIM)
        g.enabled = False
        g.liquid = None
        assert g.generate(seed) is None
        assert g.generate(seed, ctx) is None

    def test_none_seed_returns_none(self, gen):
        assert gen.generate(None) is None

    def test_reset(self, gen):
        gen.reset()
        assert gen.enabled is True


class TestDualRouteResolve:
    """[P439 O1 最后一公里] 热词直查→OOV 生成 双路分流判定"""

    def test_lookup_hit_returns_exact(self, gen):
        """lookup 命中热词：直查返回，不进入生成"""
        table = {"热词": torch.ones(DIM) * 0.5}
        v = gen.resolve("热词", lookup=lambda t: table.get(t))
        assert v is not None
        assert torch.allclose(v, torch.ones(DIM) * 0.5, atol=1e-5)

    def test_oov_goes_generation(self, gen):
        """未命中（OOV）：走液态生成，非零且维度正确"""
        table = {"热词": torch.ones(DIM) * 0.5}
        v = gen.resolve("生僻词xyz", lookup=lambda t: table.get(t))
        assert v is not None
        assert v.shape == torch.Size([DIM])
        assert v.abs().sum().item() > 0

    def test_oov_reproducible(self, gen):
        table = {"热词": torch.ones(DIM) * 0.5}
        v1 = gen.resolve("生僻词xyz", lookup=lambda t: table.get(t))
        v2 = gen.resolve("生僻词xyz", lookup=lambda t: table.get(t))
        assert torch.allclose(v1, v2, atol=1e-6)

    def test_no_lookup_degenerate_to_generation(self, gen):
        """无 lookup（零注入）：退化为纯生成，非零可复现（零回归）"""
        v = gen.resolve("任意词")
        assert v is not None
        assert v.shape == torch.Size([DIM])
        assert v.abs().sum().item() > 0

    def test_lookup_exception_falls_to_generation(self, gen):
        """lookup 抛异常：回退生成（鲁棒）"""
        def bad_lookup(_):
            raise RuntimeError("词表不可用")
        v = gen.resolve("生僻词", lookup=bad_lookup)
        assert v is not None
        assert v.shape == torch.Size([DIM])
