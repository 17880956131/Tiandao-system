"""Flash Attention 功能测试"""
import importlib.util
import os
import pytest


def _get_fa_module():
    # [Phase 6.5 P3 P4 T1] 旧路径 tiandao/engines/modeling/... 已废弃，
    # 模块迁移到 common.L4_1_models.transformer.flash.attention.mixin
    src = os.path.join(os.path.dirname(__file__), '..', 'src')
    fa_path = os.path.join(
        src, 'common', 'L4_1_models', 'transformer',
        'flash', 'attention', 'mixin.py',
    )
    spec = importlib.util.spec_from_file_location(
        "flash_attention_mixin", fa_path,
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestFlashAvailable:
    def test_returns_bool(self):
        mod = _get_fa_module()
        result = mod.is_flash_available()
        assert isinstance(result, bool)


class TestCausalAttention:
    def test_output_shape(self):
        import torch
        mod = _get_fa_module()
        B, nhead, T, hsize = 2, 4, 16, 32
        q = torch.randn(B, nhead, T, hsize)
        k = torch.randn(B, nhead, T, hsize)
        v = torch.randn(B, nhead, T, hsize)
        out = mod.causal_attention(q, k, v)
        assert out.shape == (B, nhead, T, hsize)

    def test_fallback_no_nan(self):
        import torch
        mod = _get_fa_module()
        B, nhead, T, hsize = 2, 4, 8, 16
        q = torch.randn(B, nhead, T, hsize)
        k = torch.randn(B, nhead, T, hsize)
        v = torch.randn(B, nhead, T, hsize)
        out = mod.causal_attention(q, k, v, training=False)
        assert not torch.isnan(out).any()

    def test_causal_property(self):
        import torch
        mod = _get_fa_module()
        B, nhead, T, hsize = 1, 2, 8, 16
        q = torch.randn(B, nhead, T, hsize)
        k = torch.randn(B, nhead, T, hsize)
        v = torch.randn(B, nhead, T, hsize)

        k_perturbed = k.clone()
        k_perturbed[:, :, -1, :] = 999.0

        out_original = mod.causal_attention(q, k, v, training=False)
        out_perturbed = mod.causal_attention(q, k_perturbed, v, training=False)

        assert torch.allclose(out_original[:, :, :-1, :],
                              out_perturbed[:, :, :-1, :], atol=1e-5)
