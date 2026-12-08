# -*- coding: utf-8 -*-
"""
混合精度训练上下文测试
"""
import pytest
import torch
import torch.nn as nn

try:
    from common.L2_0_tools.training.train_system.amp_context import AMPContext, amp_autocast
except ImportError:
    pytest.skip("AMP 模块未安装", allow_module_level=True)


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x):
        return self.linear(x)


class TestAMPContext:
    """AMP 上下文测试"""

    def test_amp_context_disabled(self):
        ctx = AMPContext(enabled=False)
        assert not ctx.enabled
        assert not ctx._autocast_enabled

    def test_amp_context_cpu(self):
        ctx = AMPContext(enabled=True, device_type="cpu")
        assert ctx.device_type == "cpu"
        assert ctx._dtype == torch.bfloat16

    def test_amp_autocast_context(self):
        model = SimpleModel()
        x = torch.randn(2, 10)

        with amp_autocast(enabled=False) as ctx:
            out = model(x)
            assert out.dtype == torch.float32

    def test_amp_stats(self):
        ctx = AMPContext(enabled=True, device_type="cpu")
        stats = ctx.get_stats()
        assert "enabled" in stats
        assert "device_type" in stats
        assert stats["device_type"] == "cpu"

    def test_amp_state_dict(self):
        ctx = AMPContext(enabled=True, device_type="cpu")
        state = ctx.state_dict()
        assert state["enabled"] is True
        assert state["device_type"] == "cpu"

        ctx2 = AMPContext(enabled=False, device_type="cpu")
        ctx2.load_state_dict(state)
        assert ctx2.enabled is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
