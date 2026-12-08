"""P441 四项补充组件回归测试（记忆时间导航/视觉约束/概念树/需求感知）

覆盖：导入、实例化、P373 五接口 + 协议 4 方法、零损失降级、推理接口。
运行：python -m pytest tests/test_p441_components.py -q
"""
import pytest
import torch

# ============ 记忆脑区：时间戳思维导图 ============


class TestTimelineMindmap:
    def _make(self):
        from common.L4_1_models.memory.timeline_mindmap import (
            TimelineMindmapComponent)
        return TimelineMindmapComponent()

    def test_component_contract(self):
        comp = self._make()
        assert comp.get_component_name() == "timeline_mindmap"
        assert comp.is_trainable()
        assert comp.get_train_config() is not None
        assert comp.get_default_train_config() is not None
        assert len(comp.get_trainable_params()) > 0

    def test_train_step_degrade(self):
        comp = self._make()
        result = comp.train_step({}, 0)
        assert result.loss.requires_grad
        assert float(result.loss.detach()) == 0.0

    def test_train_step_forward(self):
        comp = self._make()
        batch = {
            "memory_embeddings": torch.randn(8, 64),
            "memory_timestamps": torch.linspace(0, 100, 8),
        }
        result = comp.train_step(batch, 0)
        assert torch.isfinite(result.loss)
        result.loss.backward()
        assert any(p.grad is not None for p in comp.parameters())

    def test_time_navigation(self):
        comp = self._make()
        n1 = comp.add_node("暴雨场景A", timestamp=100.0)
        n2 = comp.add_node("暴雨场景B", timestamp=200.0, parent_id=n1)
        comp.link_nodes(n1, n2)
        nav = comp.navigate_to_time(200.0, tolerance=1.0)
        assert nav is not None and nav.node_id == n2
        assert len(comp.get_range(150.0, 250.0)) == 1
        assert len(comp.get_recent(1)) == 1
        data = comp.serialize()
        assert len(data["nodes"]) == 2


# ============ 视觉脑区：约束校验 ============


class TestVisualConstraintChecker:
    def _make(self):
        from common.L4_1_models.vision.constraint.visual_constraint_checker import (
            VisualConstraintChecker)
        comp = VisualConstraintChecker()
        comp.add_constraint("human_hand", "finger_count", 4, 6)
        comp.add_constraint("human_hand", "has_claw", 0, 0)
        return comp

    def test_component_contract(self):
        comp = self._make()
        assert comp.get_component_name() == "visual_constraint_checker"
        assert comp.get_default_train_config() is not None
        assert len(comp.get_trainable_params()) > 0

    def test_train_step_degrade(self):
        comp = self._make()
        result = comp.train_step({}, 0)
        assert float(result.loss.detach()) == 0.0

    def test_train_step_forward(self):
        comp = self._make()
        batch = {
            "detected_features": torch.randn(8, 64),
            "concept_ids": ["human_hand"] * 8,
        }
        result = comp.train_step(batch, 0)
        assert torch.isfinite(result.loss.detach())
        assert float(result.loss.detach()) < 100.0  # 量纲归一化后应 O(1)
        result.loss.backward()
        assert any(p.grad is not None for p in comp.parameters())

    def test_check(self):
        comp = self._make()
        valid, violations = comp.check("human_hand", {"finger_count": 6})
        assert valid
        valid2, viol2 = comp.check("human_hand", {"finger_count": 3})
        assert not valid2 and "finger_count" in viol2


# ============ 知识脑区：概念分类树 ============


class TestConceptClassificationTree:
    def _make(self):
        from common.L4_1_models.knowledge.concept_classification_tree import (
            ConceptClassificationTree)
        return ConceptClassificationTree()

    def test_component_contract(self):
        comp = self._make()
        assert comp.get_component_name() == "concept_classification_tree"
        assert comp.get_default_train_config() is not None
        assert len(comp.get_trainable_params()) > 0

    def test_train_step_degrade(self):
        comp = self._make()
        result = comp.train_step({}, 0)
        assert float(result.loss.detach()) == 0.0

    def test_train_step_forward(self):
        comp = self._make()
        batch = {
            "concept_embeddings": torch.randn(8, 128),
            "concept_parents": torch.zeros(8, dtype=torch.long),
        }
        result = comp.train_step(batch, 0)
        assert torch.isfinite(result.loss)
        result.loss.backward()
        assert any(p.grad is not None for p in comp.parameters())

    def test_hierarchy(self):
        comp = self._make()
        root = comp.add_concept("生物")
        ani = comp.add_concept("动物", parent_id=root)
        bird = comp.add_concept("鸟类", parent_id=ani)
        assert comp.get_path(bird) == ["生物", "动物", "鸟类"]
        assert comp.get_children(ani) == ["鸟类"]
        comp.bind_modality(bird, "text", torch.rand(128))
        assert comp.classify_feature(torch.rand(128))


# ============ 认知层：自需求感知 ============


class TestSelfDemandPerception:
    def _make(self):
        from common.L4_1_models.cognitive.demand.self_demand_perception import (
            SelfDemandPerception)
        return SelfDemandPerception()

    def test_component_contract(self):
        comp = self._make()
        assert comp.get_component_name() == "self_demand_perception"
        assert comp.get_default_train_config() is not None
        assert len(comp.get_trainable_params()) > 0

    def test_train_step_degrade(self):
        comp = self._make()
        result = comp.train_step({}, 0)
        assert float(result.loss.detach()) == 0.0

    def test_train_step_forward(self):
        comp = self._make()
        batch = {
            "task_features": torch.randn(8, 128),
            "demand_labels": torch.rand(8, 16),
        }
        result = comp.train_step(batch, 0)
        assert torch.isfinite(result.loss)
        result.loss.backward()
        assert any(p.grad is not None for p in comp.parameters())

    def test_demand_vector(self):
        comp = self._make()
        vec = comp.demand_vector(torch.rand(128))
        agg = comp.aggregate_demand(vec)
        assert set(agg.keys()) == {"data", "resources", "knowledge"}
        assert isinstance(comp.demand_summary(vec), list)
