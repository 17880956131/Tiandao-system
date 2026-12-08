"""P441 全脑引擎集成回归测试（真实接入统一训练图）

覆盖：引擎配置加载 4 新组件 → 统一优化器 → 10 步训练（loss 有限 /
grad_flow=True）→ 空 batch 降级路径。
标记 slow：引擎装配较慢，默认跳过，显式 --runslow 运行。
运行：python -m pytest tests/test_p441_integration.py -q --runslow
"""
import pytest
import torch

pytestmark = pytest.mark.slow

NEW_COMPONENTS = [
    "timeline_mindmap",
    "visual_constraint_checker",
    "concept_classification_tree",
    "self_demand_perception",
]


def _make_engine():
    from common.L4_0_engines.training.whole_brain.training_engine import (
        WholeBrainTrainingEngine)
    engine = WholeBrainTrainingEngine(device="cpu")
    engine.load_trainable_components_from_config("unified_training")
    return engine


def _make_batches(bs: int = 8) -> dict:
    return {
        "timeline_mindmap": {
            "memory_embeddings": torch.randn(bs, 64),
            "memory_timestamps": torch.linspace(0.0, 100.0, bs),
        },
        "visual_constraint_checker": {
            "detected_features": torch.randn(bs, 64),
            "concept_ids": ["human_hand"] * bs,
        },
        "concept_classification_tree": {
            "concept_embeddings": torch.randn(bs, 128),
            "concept_parents": torch.zeros(bs, dtype=torch.long),
        },
        "self_demand_perception": {
            "task_features": torch.randn(bs, 128),
            "demand_labels": torch.rand(bs, 16),
        },
    }


P441_KEYS = [
    "memory_embeddings", "memory_timestamps",
    "detected_features", "concept_ids",
    "concept_embeddings", "concept_parents",
    "task_features", "demand_labels",
]


class TestP441DataPipeline:
    """[P441] 数据管线对接：合成回退 + buffer 采样 + 真实训练循环"""

    def test_synthetic_batch_has_p441_keys(self):
        from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
            create_synthetic_batch)
        batch = create_synthetic_batch(8, device="cpu")
        missing = [k for k in P441_KEYS if k not in batch]
        assert not missing, f"合成 batch 缺 P441 键: {missing}"
        assert isinstance(batch["concept_ids"], list)
        assert batch["concept_parents"].dtype == torch.long

    def test_buffer_sample_preserves_concept_ids(self):
        from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
            WholeBrainDataBuffer)
        buf = WholeBrainDataBuffer(max_size=100, min_sample_size=4)
        for i in range(6):
            buf.add({
                "detected_features": torch.randn(64),
                "concept_ids": "human_hand" if i % 2 == 0 else "animal_paw",
                "task_features": torch.randn(128),
            })
        batch = buf.sample(4)
        assert batch is not None
        assert "concept_ids" in batch, "非 tensor 键未保留"
        assert len(batch["concept_ids"]) == 4

    def test_train_all_components_step_nonzero_loss(self):
        """真实训练循环：数据管线 batch → train_all_components_step → 4 组件不再零损失降级"""
        from common.L4_0_engines.training.whole_brain.training_engine import (
            WholeBrainTrainingEngine)
        from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
            create_synthetic_batch)
        engine = WholeBrainTrainingEngine(device="cpu")
        engine.load_trainable_components_from_config("unified_training")
        assert engine.auto_discover_and_register()
        assert engine.build_unified_optimizer() is not None

        batch = create_synthetic_batch(8, device="cpu")
        for step in range(1, 3):
            results = engine.train_all_components_step(batch, step)
            for name in NEW_COMPONENTS:
                r = results.get(name)
                assert r is not None, f"{name} 未参与协调步"
                assert not r.get("skipped", False), f"{name} 被跳过（数据键未到位）"
                assert torch.isfinite(torch.tensor(float(r["loss"])))
        # 语义组件确定性非零 loss（时间一致性/层次对比/需求MSE）
        for name in ["timeline_mindmap", "concept_classification_tree",
                     "self_demand_perception"]:
            r = results.get(name)
            assert float(r["loss"]) > 0.0, f"{name} loss 应为正"


class TestP441EngineIntegration:
    def test_components_registered(self):
        engine = _make_engine()
        comps = engine.get_trainable_components()
        missing = [c for c in NEW_COMPONENTS if c not in comps]
        assert not missing, f"新组件未注册: {missing}"

    def test_unified_optimizer_groups(self):
        engine = _make_engine()
        comps = engine.get_trainable_components()
        for name in NEW_COMPONENTS:
            engine.register_group_from_config(name, comps[name])
        opt = engine.build_unified_optimizer()
        assert opt is not None
        for name in NEW_COMPONENTS:
            assert name in engine._optimizer_groups

    def test_10_step_training_grad_flow(self):
        engine = _make_engine()
        comps = engine.get_trainable_components()
        for name in NEW_COMPONENTS:
            engine.register_group_from_config(name, comps[name])
        assert engine.build_unified_optimizer() is not None
        batches = _make_batches()
        grad_flow = {name: False for name in NEW_COMPONENTS}
        for step in range(1, 11):
            for name in NEW_COMPONENTS:
                result = engine.train_component_step(
                    name, dict(batches[name]), step, check_weight_safety=False)
                assert result is not None, f"{name} step 返回 None"
                assert torch.isfinite(
                    torch.tensor(float(result.get("loss", 0.0))))
                # 梯度流动：本组件 step 内立即检查（后续组件 zero_grad 会清梯度）
                if not grad_flow[name]:
                    comp = comps[name]
                    grad_flow[name] = any(
                        p.grad is not None and float(p.grad.abs().sum()) > 0
                        for p in comp.get_trainable_params())
        missing = [n for n in NEW_COMPONENTS if not grad_flow[n]]
        assert not missing, f"无梯度流动: {missing}"

    def test_degrade_path_via_engine(self):
        engine = _make_engine()
        for name in NEW_COMPONENTS:
            result = engine.train_component_step(
                name, {}, 1, check_weight_safety=False)
            assert result is not None
            assert float(result.get("loss", 0.0)) == 0.0

    def test_full_config_driven_assembly(self):
        """纯配置驱动完整装配：不手动注册，走引擎 auto_discover_and_register 全链路

        load_trainable_components_from_config(配置加载)
        → auto_discover_and_register(自动发现+逐组从配置注册)
        → build_unified_optimizer(统一优化器)
        → train_component_step(统一训练入口)
        """
        engine = _make_engine()
        # 1) 自动发现：引擎遍历 _trainable_components，每组从配置读 lr/wd
        results = engine.auto_discover_and_register()
        for name in NEW_COMPONENTS:
            assert results.get(name) is True, f"{name} 自动发现注册失败"
        # 2) 统一优化器：4 新组件组必须存在，且 lr 来自配置（1e-4）
        opt = engine.build_unified_optimizer()
        assert opt is not None
        groups = {g.get("name"): g for g in opt.param_groups}
        for name in NEW_COMPONENTS:
            assert name in groups, f"{name} 未进入统一优化器"
            assert abs(groups[name]["lr"] - 1e-4) < 1e-9, \
                f"{name} lr={groups[name]['lr']} != 配置 1e-4"
        # 3) 统一训练入口：10 步训练 loss 有限
        batches = _make_batches()
        for step in range(1, 11):
            for name in NEW_COMPONENTS:
                result = engine.train_component_step(
                    name, dict(batches[name]), step, check_weight_safety=False)
                assert result is not None
                assert torch.isfinite(
                    torch.tensor(float(result.get("loss", 0.0))))
