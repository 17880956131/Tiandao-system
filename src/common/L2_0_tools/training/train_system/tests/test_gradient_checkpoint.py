# -*- coding: utf-8 -*-
"""
梯度检查点测试 — GradientCheckpointing
"""
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from common.L2_0_tools.training.train_system.gradient_checkpoint import (
        CheckpointWrapper,
        SequentialCheckpointWrapper,
        GradientCheckpointManager,
        apply_checkpointing,
        CheckpointedTransformerLayer,
        estimate_memory_savings,
    )
    from common.L4_1_models.transformer import get_transformer_class
    DeepTransformerStack = get_transformer_class("deep_transformer_stack")
except Exception:
    pytest.skip("梯度检查点模块未安装", allow_module_level=True)


class TestCheckpointWrapper:
    """检查点包装器测试"""

    def test_checkpoint_wrapper_basic(self):
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 10)

            def forward(self, x):
                return self.linear(x)

        model = SimpleModel()
        wrapper = CheckpointWrapper(model, use_checkpoint=True)

        x = torch.randn(2, 10, requires_grad=True)
        model.train()

        output = wrapper(x)
        output.sum().backward()

        assert output.shape == (2, 10)
        assert x.grad is not None

    def test_checkpoint_wrapper_disabled(self):
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 10)

            def forward(self, x):
                return self.linear(x)

        model = SimpleModel()
        wrapper = CheckpointWrapper(model, use_checkpoint=False)

        x = torch.randn(2, 10, requires_grad=True)
        model.train()

        output = wrapper(x)
        output.sum().backward()

        assert output.shape == (2, 10)
        assert x.grad is not None


class TestGradientCheckpointManager:
    """梯度检查点管理器测试"""

    def test_manager_enable_disable(self):
        manager = GradientCheckpointManager()
        assert not manager.should_checkpoint("test")

        manager.enable()
        assert manager.should_checkpoint("test")

        manager.disable()
        assert not manager.should_checkpoint("test")

    def test_manager_per_module_config(self):
        manager = GradientCheckpointManager()

        manager.set_module_config("layer_0", True)
        manager.set_module_config("layer_1", False)

        assert manager.should_checkpoint("layer_0")
        assert not manager.should_checkpoint("layer_1")

    def test_manager_wrap_module(self):
        manager = GradientCheckpointManager()
        manager.enable()

        model = nn.Linear(10, 10)
        wrapped = manager.wrap_module(model, "test")

        assert isinstance(wrapped, CheckpointWrapper)

    def test_manager_stats(self):
        manager = GradientCheckpointManager()
        manager.enable()

        manager.record_forward(checkpointed=True)
        manager.record_forward(checkpointed=False)
        manager.record_recomputation()

        stats = manager.get_stats()
        assert stats["forward_calls"] == 2
        assert stats["checkpoint_activations"] == 1
        assert stats["recomputations"] == 1


class TestSequentialCheckpointWrapper:
    """序列检查点包装器测试"""

    def test_sequential_checkpoint(self):
        layers = [nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5)]
        wrapper = SequentialCheckpointWrapper(layers, segments=2, use_checkpoint=True)

        x = torch.randn(2, 10, requires_grad=True)
        wrapper.train()

        output = wrapper(x)
        output.sum().backward()

        assert output.shape == (2, 5)
        assert x.grad is not None


class TestCheckpointedTransformerLayer:
    """检查点 Transformer 层测试"""

    def test_checkpointed_transformer_layer(self):
        attention = nn.MultiheadAttention(128, 4, batch_first=True)
        ffn = nn.Sequential(
            nn.Linear(128, 512),
            nn.GELU(),
            nn.Linear(512, 128),
        )

        layer = CheckpointedTransformerLayer(
            attention, ffn,
            checkpoint_attention=True,
            checkpoint_ffn=True,
        )

        x = torch.randn(2, 10, 128, requires_grad=True)
        layer.train()

        output = layer(x)
        output.sum().backward()

        assert output.shape == (2, 10, 128)
        assert x.grad is not None


class TestDeepTransformerStackIntegration:
    """DeepTransformerStack 集成测试"""

    def test_deep_transformer_checkpoint_stats(self):
        stack = DeepTransformerStack(d_model=64, num_layers=3, num_heads=2)

        stats = stack.get_checkpoint_stats()
        assert "enabled" in stats

        stack.enable_checkpointing(True)
        stats = stack.get_checkpoint_stats()
        assert stats["enabled"] is True

        stack.enable_checkpointing(False)
        stats = stack.get_checkpoint_stats()
        assert stats["enabled"] is False

    def test_deep_transformer_forward_with_checkpoint(self):
        stack = DeepTransformerStack(d_model=64, num_layers=3, num_heads=2)

        x = torch.randn(1, 8, 64, requires_grad=True)
        stack.train()

        result = stack(x)
        output = result["output"]
        output.sum().backward()

        assert output.shape == (1, 8, 64)
        assert x.grad is not None
        assert result["num_layers_used"] == 3


class TestMemoryEstimation:
    """内存估算测试"""

    def test_estimate_memory_savings(self):
        savings = estimate_memory_savings(
            num_layers=6,
            hidden_dim=128,
            seq_len=16,
            batch_size=2,
            checkpoint_ratio=0.5,
        )

        assert "saved_mb" in savings
        assert "saved_pct" in savings
        assert savings["saved_pct"] == 50.0
        assert savings["saved_mb"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])