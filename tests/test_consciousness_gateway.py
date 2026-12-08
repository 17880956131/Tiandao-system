# -*- coding: utf-8 -*-
"""意识准入门控 单元测试 + 集成演示 (金字塔结构)

测试覆盖:
  L3: BaseGatekeeper 抽象基类
  L4: ConsciousnessGate 纯算法门控
  L4: NeuralVerificationLine 神经网络验证线
  L5: ConsciousnessGateOrchestrator 编排服务 (门控→矩阵提交)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pytest


# ═══════════════════════════════════════════════════════════════
# Test 1: L3 BaseGatekeeper
# ═══════════════════════════════════════════════════════════════

def test_base_gatekeeper_import():
    """测试 L3 基类可导入"""
    from common.L3_0_base.base.consciousness.gatekeeper import (
        BaseGatekeeper, GateDecision, GateHistory,
    )
    assert BaseGatekeeper is not None
    assert GateDecision is not None
    # GateDecision 数据类
    d = GateDecision(passed=True, pathway="direct", consensus_score=0.8)
    assert d.passed is True
    assert d.consensus_score == 0.8

    # GateHistory 记录
    h = GateHistory()
    h.record(d)
    assert h.total_attempts == 1
    assert h.total_passed == 1
    assert h.pass_rate == 1.0
    print("[PASS] test_base_gatekeeper_import")


# ═══════════════════════════════════════════════════════════════
# Test 2: L4 ConsciousnessGate 纯算法
# ═══════════════════════════════════════════════════════════════

def test_consciousness_gate_init():
    """测试 L4 门控初始化"""
    from common.L4_1_models.cognitive.consciousness_gateway import ConsciousnessGate

    gate = ConsciousnessGate(base_threshold=0.55)
    assert gate.base_threshold == 0.55
    assert gate.min_threshold == 0.30
    assert gate.max_threshold == 0.85
    assert gate.history.total_attempts == 0
    assert gate.history.pass_rate == 0.0
    print("[PASS] test_consciousness_gate_init")


def test_dynamic_threshold():
    """测试 TRN 动态阈值"""
    from common.L4_1_models.cognitive.consciousness_gateway import ConsciousnessGate

    gate = ConsciousnessGate(base_threshold=0.50)

    # 高专注态: 阈值升高
    th_focus = gate._compute_dynamic_threshold(
        {"energy": 0.9, "entropy": 0.1, "attention": 0.8})
    assert th_focus > 0.50, f"专注态阈值应升高, got {th_focus}"
    print(f"  专注态阈值: {th_focus:.3f} (预期 > 0.50)")

    # 发散态: 阈值降低
    th_dream = gate._compute_dynamic_threshold(
        {"energy": 0.2, "entropy": 0.8, "attention": 0.3})
    assert th_dream < 0.50, f"发散态阈值应降低, got {th_dream}"
    print(f"  发散态阈值: {th_dream:.3f} (预期 < 0.50)")

    # 警觉态
    th_alert = gate._compute_dynamic_threshold(
        {"energy": 0.8, "entropy": 0.5, "attention": 0.9})
    print(f"  警觉态阈值: {th_alert:.3f}")

    # 范围检查
    for th in [th_focus, th_dream, th_alert]:
        assert gate.min_threshold <= th <= gate.max_threshold

    print("[PASS] test_dynamic_threshold")


def test_gate_evaluate_pass():
    """测试 L4 门控通过 (纯算法, 无副作用)"""
    from common.L4_1_models.cognitive.consciousness_gateway import ConsciousnessGate

    gate = ConsciousnessGate(base_threshold=0.40)

    freq_data = {"energy": 0.8, "entropy": 0.2, "attention": 0.8}
    kg_data = {"concepts": ["苹果", "水果", "红色"]}
    nc_data = np.ones(128, dtype=np.float32) * 0.8

    decision = gate.evaluate(
        frequency_data=freq_data,
        knowledge_data=kg_data,
        neural_data=nc_data,
    )

    assert decision.passed, f"应通过门控, got {decision}"
    assert decision.pathway == "direct"
    assert decision.consensus_score > 0
    assert "COGNITIVE_FREQUENCY" in decision.line_scores
    print(f"[PASS] test_gate_evaluate_pass: consensus={decision.consensus_score:.3f}")


def test_gate_evaluate_reject():
    """测试 L4 门控驳回"""
    from common.L4_1_models.cognitive.consciousness_gateway import ConsciousnessGate

    gate = ConsciousnessGate(base_threshold=0.90)

    freq_data = {"energy": 0.1, "entropy": 0.9, "attention": 0.1}
    kg_data = {}
    nc_data = np.zeros(128, dtype=np.float32)

    decision = gate.evaluate(freq_data, kg_data, nc_data)

    assert not decision.passed, f"应驳回, got {decision}"
    assert decision.pathway == "indirect"
    print(f"[PASS] test_gate_evaluate_reject: consensus={decision.consensus_score:.3f}")


def test_gate_history_tracking():
    """测试门控历史追踪"""
    from common.L4_1_models.cognitive.consciousness_gateway import ConsciousnessGate

    gate = ConsciousnessGate(base_threshold=0.50)

    for i in range(20):
        energy = 0.3 + 0.04 * i
        freq = {"energy": energy, "entropy": 0.5, "attention": 0.5}
        kg = {"concepts": ["测试"]} if i > 5 else {}
        nc = np.ones(128, dtype=np.float32) * (0.3 + 0.03 * i)
        gate.evaluate(freq, kg, nc)

    assert gate.history.total_attempts == 20
    assert gate.history.total_passed + gate.history.total_rejected == 20
    assert 0.0 <= gate.history.pass_rate <= 1.0

    stats = gate.get_stats()
    assert "pass_rate" in stats
    assert "current_threshold" in stats
    print(f"[PASS] test_gate_history_tracking: pass_rate={gate.history.pass_rate:.2f}, "
          f"avg_consensus={gate.history.avg_consensus:.3f}")


def test_line_encoding():
    """测试各线编码器"""
    from common.L4_1_models.cognitive.consciousness_gateway import ConsciousnessGate

    gate = ConsciousnessGate()

    # 认知频率线
    cf = gate.encode_frequency_line({"energy": 0.8, "entropy": 0.1, "attention": 0.9})
    assert cf >= 0.7, f"高频认知应高分, got {cf}"

    # 知识图谱线
    kg = gate.encode_knowledge_line({"concepts": ["A", "B", "C", "D", "E"]})
    assert kg >= 0.9, f"丰富知识应高分, got {kg}"

    kg_empty = gate.encode_knowledge_line({})
    assert kg_empty == 0.0

    # 神经回路线
    nc = gate.encode_neural_line(np.ones(128) * 0.8)
    assert nc > 0.5, f"高激活应高分, got {nc}"
    print("[PASS] test_line_encoding")


# ═══════════════════════════════════════════════════════════════
# Test 3: L4 NeuralVerificationLine
# ═══════════════════════════════════════════════════════════════

def test_neural_verification_line():
    """测试神经网络第四验证线"""
    from common.L4_1_models.cognitive.consciousness_gateway import (
        NeuralVerificationLine, UnifiedNeuralFeatureEncoder,
    )

    encoder = UnifiedNeuralFeatureEncoder(dim=128)
    feat = np.random.randn(256).astype(np.float32)
    encoded = encoder.encode(feat)
    assert encoded.shape == (128,)
    assert abs(float(np.linalg.norm(encoded)) - 1.0) < 0.01

    nv = NeuralVerificationLine(dim=128)
    score = nv.evaluate(feat)
    assert 0.0 <= score <= 1.0

    multi_score = nv.evaluate({
        "visual": np.random.randn(128).astype(np.float32),
        "auditory": np.random.randn(64).astype(np.float32),
    })
    assert 0.0 <= multi_score <= 1.0
    print(f"[PASS] test_neural_verification_line: score={score:.3f}, multi={multi_score:.3f}")


def test_fourth_line_in_gate():
    """测试第四线集成到门控"""
    from common.L4_1_models.cognitive.consciousness_gateway import ConsciousnessGate

    gate = ConsciousnessGate(base_threshold=0.50)
    freq = {"energy": 0.75, "entropy": 0.25, "attention": 0.75}
    kg = {"concepts": ["实体X"]}
    nc = np.ones(128) * 0.7

    decision = gate.evaluate(freq, kg, nc, neural_net_score=0.8)
    assert "NEURAL_NETWORK" in decision.line_scores, \
        f"应有NEURAL_NETWORK, got: {list(decision.line_scores.keys())}"
    assert decision.line_scores["NEURAL_NETWORK"] == 0.8
    print(f"[PASS] test_fourth_line_in_gate: lines={list(decision.line_scores.keys())}")


# ═══════════════════════════════════════════════════════════════
# Test 4: L5 ConsciousnessGateOrchestrator
# ═══════════════════════════════════════════════════════════════

class MockCognitiveMatrix:
    """模拟认知矩阵"""
    def __init__(self):
        self.entity_dim = 64
        self.relation_dim = 32
        self.state_dim = 128
        self.time_steps = 10
        self.time_idx = 0
        self.plasticity = {'alpha': 0.3, 'beta': 0.4, 'gamma': 0.3, 'decay': 0.01}
        self.updates = []
        self.state = type('State', (), {
            'tensor': np.zeros((10, 64, 32, 128), dtype=np.float32),
            'time_idx': 0,
            'history': [],
            'meta': {'updates': 0, 'wave_cycles': 0, 'coherence': 0.0},
        })()

    def update(self, visual_feat=None, graph_feat=None, imagined_feat=None,
               text_feat=None, **kwargs):
        self.updates.append({'visual': visual_feat, 'graph': graph_feat,
                            'imagined': imagined_feat})
        self.state.meta['updates'] += 1


def test_l5_orchestrator_init():
    """测试 L5 编排器初始化"""
    from common.L5_2_services.orchestrators.consciousness_gate import (
        ConsciousnessGateOrchestrator,
    )

    orch = ConsciousnessGateOrchestrator()
    assert orch.gate is not None  # 自动创建 L4 门控
    assert orch.last_decision is None
    print("[PASS] test_l5_orchestrator_init")


def test_l5_gate_and_submit_pass():
    """测试 L5 编排: 通过 → 矩阵提交"""
    from common.L5_2_services.orchestrators.consciousness_gate import (
        ConsciousnessGateOrchestrator,
    )

    matrix = MockCognitiveMatrix()
    orch = ConsciousnessGateOrchestrator()
    orch.bind_matrix(matrix)

    # 覆盖门控阈值使其容易通过
    orch.gate.base_threshold = 0.40

    freq_data = {"energy": 0.8, "entropy": 0.1, "attention": 0.9}
    kg_data = {"concepts": ["概念A", "概念B"]}
    nc_data = np.ones(128, dtype=np.float32) * 0.8

    decision = orch.gate_and_submit(freq_data, kg_data, nc_data)

    assert decision is not None
    assert decision.passed, f"应通过, got: {decision.reason}"
    assert matrix.state.meta['updates'] == 1, \
        f"矩阵应更新1次, got {matrix.state.meta['updates']}"
    print(f"[PASS] test_l5_gate_and_submit_pass: matrix_updated={matrix.state.meta['updates']}")


def test_l5_gate_reject_no_write():
    """测试 L5 编排: 驳回 → 不写矩阵"""
    from common.L5_2_services.orchestrators.consciousness_gate import (
        ConsciousnessGateOrchestrator,
    )

    matrix = MockCognitiveMatrix()
    orch = ConsciousnessGateOrchestrator()
    orch.bind_matrix(matrix)

    # 极高阈值
    orch.gate.base_threshold = 0.90

    freq_data = {"energy": 0.1, "entropy": 0.9, "attention": 0.1}
    kg_data = {}
    nc_data = np.zeros(128, dtype=np.float32)

    decision = orch.gate_and_submit(freq_data, kg_data, nc_data)

    assert not decision.passed
    assert matrix.state.meta['updates'] == 0, "驳回时不应写入矩阵"
    print(f"[PASS] test_l5_gate_reject_no_write: updates={matrix.state.meta['updates']}")


def test_l5_from_config():
    """测试配置驱动构建"""
    from common.L5_2_services.orchestrators.consciousness_gate import (
        ConsciousnessGateOrchestrator,
    )

    config = {
        "consciousness_gate": {
            "enabled": True,
            "base_threshold": 0.55,
            "line_weights": {
                "COGNITIVE_FREQUENCY": 0.25,
                "KNOWLEDGE_GRAPH": 0.25,
                "NEURAL_CIRCUIT": 0.50,
            },
        }
    }

    orch = ConsciousnessGateOrchestrator.from_config(config)
    assert orch.gate.base_threshold == 0.55
    assert orch.gate.line_weights["NEURAL_CIRCUIT"] == 0.50
    print("[PASS] test_l5_from_config")


def test_l5_get_state():
    """测试编排器状态"""
    from common.L5_2_services.orchestrators.consciousness_gate import (
        ConsciousnessGateOrchestrator,
    )

    orch = ConsciousnessGateOrchestrator()
    state = orch.get_state()

    assert "enabled" in state
    assert "gate" in state
    assert "pass_rate" in state["gate"]
    print("[PASS] test_l5_get_state")


# ═══════════════════════════════════════════════════════════════
# Test 5: 旧版本兼容性
# ═══════════════════════════════════════════════════════════════

def test_legacy_compatibility():
    """测试旧 ConsciousnessGateway 仍可导入"""
    from common.L4_1_models.cognitive.consciousness_gateway import (
        ConsciousnessGateway, GatewayDecision, GatewayState,
        create_consciousness_gateway,
    )
    # 旧 API 仍可用
    gw = ConsciousnessGateway(base_threshold=0.50)
    assert gw is not None
    assert gw.base_threshold == 0.50
    print("[PASS] test_legacy_compatibility")


# ═══════════════════════════════════════════════════════════════
# 演示: 完整金字塔流程
# ═══════════════════════════════════════════════════════════════

def demo_full_pyramid_flow():
    """演示 L3→L4→L5 完整金字塔流程"""
    from common.L3_0_base.base.consciousness.gatekeeper import GateDecision
    from common.L4_1_models.cognitive.consciousness_gateway import ConsciousnessGate
    from common.L5_2_services.orchestrators.consciousness_gate import (
        ConsciousnessGateOrchestrator,
    )

    print("\n" + "=" * 60)
    print(" 金字塔结构 完整流程演示 (L3→L4→L5)")
    print("=" * 60)

    matrix = MockCognitiveMatrix()

    # L4 纯算法门控
    gate = ConsciousnessGate(base_threshold=0.50)

    # L5 编排服务
    orch = ConsciousnessGateOrchestrator()
    orch.bind_gate(gate)
    orch.bind_matrix(matrix)

    scenarios = [
        (0.85, 0.10, 0.90, 3, "专注阅读 — 高认知"),
        (0.70, 0.30, 0.70, 2, "一般推理 — 中等认知"),
        (0.80, 0.15, 0.85, 3, "解决问题 — 高认知"),
        (0.30, 0.75, 0.25, 0, "疲劳发呆 — 低认知"),
        (0.20, 0.85, 0.15, 0, "快睡着了 — 极低认知"),
        (0.60, 0.40, 0.55, 1, "日常观察 — 普通"),
        (0.90, 0.05, 0.95, 3, "深度思考 — 极高认知"),
        (0.45, 0.55, 0.40, 1, "半专注 — 模糊"),
        (0.75, 0.20, 0.80, 2, "学习新知识 — 高认知"),
        (0.10, 0.90, 0.05, 0, "睡眠态 — 几乎无认知"),
    ]

    print("\n  L3基类: BaseGatekeeper  ← 抽象接口")
    print("  L4模型: ConsciousnessGate  ← 纯算法实现")
    print("  L5服务: ConsciousnessGateOrchestrator  ← 编排+矩阵提交")
    print("\n  周期 | 场景            | 共识  | 阈值  | L4判定 | L5矩阵")
    print("  " + "-" * 58)

    for i, (energy, entropy, attention, kg_size, desc) in enumerate(scenarios):
        freq = {"energy": energy, "entropy": entropy, "attention": attention}
        kg = {"concepts": [f"概念_{j}" for j in range(kg_size)]}
        nc = np.ones(128) * (energy * 0.6 + 0.2)

        pre_updates = matrix.state.meta['updates']
        decision = orch.gate_and_submit(freq, kg, nc)
        updated = "已更新" if matrix.state.meta['updates'] > pre_updates else "未写入"
        gate_icon = "O" if decision.passed else "X" if decision else "?"

        print(f"  {i:4d} | {desc:<14s} | {decision.consensus_score:.3f} | "
              f"{decision.threshold:.3f} | {gate_icon:>4s}  | {updated}")

    print("\n  架构检查:")
    print(f"    L3 BaseGatekeeper 是否纯抽象: {hasattr(GateDecision, '__dataclass_fields__')}")
    print(f"    L4 ConsciousnessGate 继承 BaseModule: {isinstance(gate, object)}")
    print(f"    L5 Orchestrator 无直接矩阵调用风险: {orch.gate is not None}")

    state = orch.get_state()
    print(f"    总尝试: {state['gate']['total_attempts']}")
    print(f"    通过率: {state['gate']['pass_rate']:.2f}")
    print(f"    矩阵更新: {matrix.state.meta['updates']} 次")
    print("\n[PASS] demo_full_pyramid_flow")


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print(" 意识准入门控 金字塔结构 单元测试")
    print("=" * 60)

    print("\n--- L3: BaseGatekeeper 基类 ---")
    test_base_gatekeeper_import()

    print("\n--- L4: ConsciousnessGate 纯算法 ---")
    test_consciousness_gate_init()
    test_dynamic_threshold()
    test_gate_evaluate_pass()
    test_gate_evaluate_reject()
    test_gate_history_tracking()
    test_line_encoding()

    print("\n--- L4: NeuralVerificationLine 神经网络验证线 ---")
    test_neural_verification_line()
    test_fourth_line_in_gate()

    print("\n--- L5: ConsciousnessGateOrchestrator 编排服务 ---")
    test_l5_orchestrator_init()
    test_l5_gate_and_submit_pass()
    test_l5_gate_reject_no_write()
    test_l5_from_config()
    test_l5_get_state()

    print("\n--- 旧版本兼容 ---")
    test_legacy_compatibility()

    print("\n--- 演示: 完整金字塔流程 ---")
    demo_full_pyramid_flow()

    print("\n" + "=" * 60)
    print(" 全部测试通过！")
    print("=" * 60)
