import sys, os, importlib.util
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import pytest


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skip(reason="P1047: WorldModelFactory/world_model_factory 在跟踪 src 中不存在，组件未移植；旧 tiandao.* 导入为死引用，待真实实现落地后恢复")
class TestWorldModelFactory:
    def test_create_base_variant(self):
        from tiandao.engines.world.world_model_factory import WorldModelFactory
        factory = WorldModelFactory()
        model = factory.create("base")
        assert model is not None

    def test_create_simplified(self):
        from tiandao.engines.world.world_model_factory import WorldModelFactory
        factory = WorldModelFactory()
        model = factory.create("simplified")
        assert model is not None

    def test_factory_stats(self):
        from tiandao.engines.world.world_model_factory import WorldModelFactory
        factory = WorldModelFactory()
        model = factory.create("base")
        assert model is not None


class TestModularAttention:
    # [Phase 6.5 P3 P4 T2] 旧路径 src/tiandao/engines/modeling/... 已废弃，
    # 模块迁移到 src/common/L4_1_models/transformer/variants/modular_attention.py
    _MODULAR_ATTN_PATH = 'src/common/L4_1_models/transformer/variants/modular_attention.py'

    def test_four_head_forward(self):
        mod = _load_module(
            'modular_attention',
            self._MODULAR_ATTN_PATH)
        import torch
        attn = mod.ModularAttention(d_model=256, variant=mod.AttentionVariant.FOUR_HEAD)
        x = torch.randn(4, 32, 256)
        out = attn(x)
        assert out is not None

    def test_optimized_flash(self):
        mod = _load_module(
            'modular_attention',
            self._MODULAR_ATTN_PATH)
        import torch
        attn = mod.ModularAttention(d_model=128, variant=mod.AttentionVariant.OPTIMIZED)
        x = torch.randn(2, 16, 128)
        out = attn(x)
        assert out is not None

    def test_four_head_variant(self):
        mod = _load_module(
            'modular_attention',
            self._MODULAR_ATTN_PATH)
        import torch
        attn = mod.ModularAttention(d_model=128, variant=mod.AttentionVariant.FOUR_HEAD)
        x = torch.randn(2, 64, 128)
        out = attn(x)
        assert out is not None


@pytest.mark.skip(reason="P1047: UnifiedCognitiveMatrix/unified_cognitive_strategy 在跟踪 src 中不存在，组件未移植；旧 tiandao.* 导入为死引用，待真实实现落地后恢复")
class TestCognitiveStrategy:
    def test_mode_count(self):
        from tiandao.engines.cognitive.strategy.unified_cognitive_strategy import (
            UnifiedCognitiveMatrix, CognitiveMode)
        matrix = UnifiedCognitiveMatrix()
        modes = matrix.get_all_modes()
        assert len(modes) > 0

    def test_has_strategies(self):
        from tiandao.engines.cognitive.strategy.unified_cognitive_strategy import UnifiedCognitiveMatrix
        matrix = UnifiedCognitiveMatrix()
        assert matrix._registry is not None


@pytest.mark.skip(reason="P1047: C4SecurityChain/c4_security_chain 在跟踪 src 中不存在，组件未移植；旧 tiandao.* 导入为死引用，待真实实现落地后恢复")
class TestC4SecurityChain:
    def test_process_event(self):
        from tiandao.core.c4_security_chain import C4SecurityChain, SecurityEvent
        chain = C4SecurityChain()
        evt = SecurityEvent(
            source="test_agent", event_type="api_call",
            severity="low", data={"endpoint": "/test"})
        decision = chain.process(evt)
        assert decision.action in ("allow", "warn", "block")

    def test_get_stats(self):
        from tiandao.core.c4_security_chain import C4SecurityChain
        chain = C4SecurityChain()
        stats = chain.get_stats()
        assert "events_processed" in stats
        assert "security_score" in stats


@pytest.mark.skip(reason="P1047: GodelMetaPolicy/godel_meta_policy 在跟踪 src 中不存在，组件未移植；旧 tiandao.* 导入为死引用，待真实实现落地后恢复")
class TestGodelMeta:
    def test_instantiate(self):
        from tiandao.engines.research.godel.godel_meta_policy import GodelMetaPolicy
        bridge = GodelMetaPolicy()
        stats = bridge.get_stats()
        assert "total_steps" in stats

    def test_get_action(self):
        from tiandao.engines.research.godel.godel_meta_policy import (
            GodelMetaPolicy, extract_meta_state)
        from dataclasses import dataclass, field
        import numpy as np

        @dataclass
        class MockSnap:
            recent_losses = [0.5, 0.4, 0.6, 0.7]
            hilbert_entropy = 0.5
            weight_stats = {"health_score": 80.0}
            coherence_score = 0.4
            understanding_score = 50.0

        meta = GodelMetaPolicy()
        state = extract_meta_state(MockSnap())
        action = meta.get_action(state)
        assert 0 <= action <= 4
