"""BaseJEPAEncoder JEPA编码器回归测试

覆盖：实例化、encode输出维度、无NaN
"""
import pytest
import torch


def test_jepa_encoder_import():
    from common.L3_0_base.models_cognitive.jepa.base_encoder import BaseJEPAEncoder
    assert BaseJEPAEncoder is not None


def test_jepa_encoder_instantiate():
    from common.L3_0_base.models_cognitive.jepa.base_encoder import BaseJEPAEncoder
    enc = BaseJEPAEncoder(input_dim=64, latent_dim=16, hidden_dim=32)
    assert enc.input_dim == 64
    assert enc._latent_dim == 16


def test_jepa_encoder_encode_dim():
    from common.L3_0_base.models_cognitive.jepa.base_encoder import BaseJEPAEncoder
    enc = BaseJEPAEncoder(input_dim=64, latent_dim=16, hidden_dim=32)
    x = torch.randn(4, 64)
    try:
        out = enc.encode(x)
        assert out is not None
        if isinstance(out, torch.Tensor):
            assert out.shape[0] == 4
            assert not torch.any(torch.isnan(out))
    except NotImplementedError:
        pytest.skip("BaseJEPAEncoder.encode is abstract")
