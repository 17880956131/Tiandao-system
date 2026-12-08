"""SNN脉冲神经网络 surrogate gradient 回归测试

覆盖：surrogate_spike_apply前向、get_surrogate_gradient、无NaN
"""
import pytest
import torch
import numpy as np


def test_surrogate_gradient_import():
    from common.L4_1_models.snn.surrogate_gradient import surrogate_spike_apply, get_surrogate_gradient
    assert surrogate_spike_apply is not None
    assert get_surrogate_gradient is not None


def test_surrogate_spike_apply():
    from common.L4_1_models.snn.surrogate_gradient import surrogate_spike_apply
    membrane = torch.randn(4, 8)
    spikes = surrogate_spike_apply(membrane, threshold=1.0)
    assert spikes is not None
    if isinstance(spikes, torch.Tensor):
        assert spikes.shape == membrane.shape
        assert not torch.any(torch.isnan(spikes))


def test_get_surrogate_gradient():
    from common.L4_1_models.snn.surrogate_gradient import get_surrogate_gradient
    membrane = np.random.randn(4, 8).astype(np.float32)
    grad = get_surrogate_gradient(membrane, threshold=1.0)
    assert grad is not None
    if isinstance(grad, np.ndarray):
        assert grad.shape == membrane.shape
        assert not np.any(np.isnan(grad))
