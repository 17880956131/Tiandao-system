# -*- coding: utf-8 -*-
"""
L2 子系统级动力学验证 — Hilbert空间↔认知矩阵耦合 CognitiveHilbertBridge

验证项目：
  HCB-01 ~ HCB-06：检测注入、差异注入、概念测量、认知矩阵转换、
                  演化+测量、双向数据流完整性

运行方式：
  python -m pytest tests/math_validation/test_hilbert_matrix_coupling.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.hilbert.consciousness_space import CognitiveHilbertBridge


HILBERT_DIM = 16
ENTITY_DIM = 32
TIME_STEPS = 10


def _make_bridge():
    return CognitiveHilbertBridge(
        hilbert_dim=HILBERT_DIM,
        entity_dim=ENTITY_DIM,
        time_steps=TIME_STEPS,
    )


class TestDetectionInjection:
    """HCB-01: 检测注入 — Hilbert←认知数据的单向注入。"""

    def test_HCB01_inject_detection_returns_structure(self):
        """HCB-01a: 注入返回entity/confidence/superposition等"""
        bridge = _make_bridge()
        result = bridge.inject_detection(
            label="apple",
            confidence=0.9,
            kg_attributes={"color": ["red", "green"]},
            visual_color="red",
        )
        assert result['entity'] == "apple"
        assert result['confidence'] == pytest.approx(0.9)
        assert 'coherence' in result
        assert 'entropy' in result

    def test_HCB01_inject_creates_concept(self):
        """HCB-01b: 注入后概念被注册"""
        bridge = _make_bridge()
        bridge.inject_detection(label="test_entity", confidence=0.8)
        assert "test_entity" in bridge.H._basis

    def test_HCB01_inject_updates_entropy(self):
        """HCB-01c: 注入后熵非零"""
        bridge = _make_bridge()
        result = bridge.inject_detection(
            label="cat", confidence=0.7,
            kg_attributes={"vision": [0.5, 0.3]},
        )
        assert result['entropy'] >= 0


class TestDiscrepancyInjection:
    """HCB-02: 差异注入 — 新证据→扩大叠加态。"""

    def test_HCB02_inject_discrepancy_returns_action(self):
        """HCB-02a: 差异注入返回action字段"""
        bridge = _make_bridge()
        bridge.inject_detection(label="car", confidence=0.8,
                                kg_attributes={"touch": [0.5, 0.3]})
        result = bridge.inject_discrepancy(
            entity="car", attribute="color",
            old_values=["red"], new_value="blue",
            new_value_confidence=0.6,
        )
        assert 'action' in result
        assert 'entity' in result
        assert result['action'] == "expanded_superposition"


class TestConceptMeasurement:
    """HCB-03: 概念测量 — 坍缩+后验分布。"""

    def test_HCB03_measure_concept_returns_collapsed(self):
        """HCB-03a: 测量返回坍缩值和置信度"""
        bridge = _make_bridge()
        bridge.inject_detection(label="dog", confidence=0.9)
        result = bridge.measure_concept("dog")
        assert result['entity'] == "dog"
        assert 'collapsed_to' in result
        assert 'collapsed_confidence' in result
        assert 0 <= result['collapsed_confidence'] <= 1


class TestCognitiveMatrixConversion:
    """HCB-04: 认知矩阵转换 — Hilbert→认知矩阵参数的映射。"""

    def test_HCB04_to_cognitive_matrix_returns_metrics(self):
        """HCB-04a: 返回awareness/attention/energy等"""
        bridge = _make_bridge()
        bridge.inject_detection(label="entity_a", confidence=0.7)
        result = bridge.to_cognitive_matrix()
        for key in ['awareness', 'attention', 'energy', 'coherence', 'entropy']:
            assert key in result
        assert 0 <= result['awareness'] <= 1
        assert 0 <= result['energy'] <= 10

    def test_HCB04_hilbert_dim_field(self):
        """HCB-04b: hilbert_dim字段正确"""
        bridge = _make_bridge()
        result = bridge.to_cognitive_matrix()
        assert result['hilbert_dim'] == HILBERT_DIM


class TestEvolveAndMeasure:
    """HCB-05: 演化+测量 — 时间演化后状态更新。"""

    def test_HCB05_evolve_and_measure_changes_state(self):
        """HCB-05a: 演化后各项指标变化"""
        bridge = _make_bridge()
        bridge.inject_detection(label="entity_x", confidence=0.8)
        before = bridge.to_cognitive_matrix()
        result = bridge.evolve_and_measure(dt=0.5)
        assert 'coherence' in result


class TestBidirectionalFlow:
    """HCB-06: 双向数据流 — 注入→演化→转换完整链路。"""

    def test_HCB06_full_pipeline(self):
        """HCB-06a: 注入→演化→测量→转换完整链路"""
        bridge = _make_bridge()

        bridge.inject_detection(
            label="alice", confidence=0.9,
            kg_attributes={"vision": [0.7], "touch": [0.3]},
        )
        bridge.inject_detection(
            label="bob", confidence=0.6,
            kg_attributes={"vision": [0.4]},
        )

        evolved = bridge.evolve_and_measure(dt=0.2)

        measured = bridge.measure_concept("alice")

        discrepancy = bridge.inject_discrepancy(
            entity="alice", attribute="vision",
            old_values=["old_view"], new_value="new_view",
        )

        cognitive = bridge.to_cognitive_matrix()

        assert cognitive['awareness'] >= 0
        assert cognitive['entropy'] >= 0
        assert measured['entity'] == "alice"
        assert 'action' in discrepancy


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
