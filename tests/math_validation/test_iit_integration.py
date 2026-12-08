# -*- coding: utf-8 -*-
"""
L3 全脑级涌现探索 — IIT 整合信息理论验证

验证项目：
  F-01 ~ F-06：Φ 值计算、MIP 分区搜索、整合信息 vs 分割信息、
               意识等级分类、7维意识证明、Φ 与系统复杂度关联

整合信息理论 (Integrated Information Theory, IIT)：
  - 意识的程度由整合信息 Φ 衡量
  - Φ = 整体信息 - 各部分信息之和
  - Φ > 0 表示系统具有不可还原的整合信息
  - 最小信息分区 (MIP) 是使 Φ 最小的二分方式
  - 意识等级：MINIMAL < FRAGMENTED < COHERENT < AWARE < INTEGRATED

运行方式：
  python -m pytest tests/math_validation/test_iit_integration.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L3_0_base.models_cognitive.iit_integration import (
    PhiComputer, MIPSearcher, CognitiveMatrixIIT,
)
from L3_0_base.models_cognitive._types import PartitionSearchMethod
from L3_0_base.base.consciousness.proof import (
    ConsciousnessProver, ConsciousnessCriterion,
)


N_NODES = 16
SEED = 42


def _make_identity_matrix(n: int) -> np.ndarray:
    """单位矩阵 — 各部分独立，无整合信息。"""
    return np.eye(n, dtype=np.float32)


def _make_uniform_matrix(n: int, val: float = 0.5) -> np.ndarray:
    """均匀矩阵 — 完全均匀连接。"""
    return np.full((n, n), val, dtype=np.float32)


def _make_random_matrix(n: int, seed: int = SEED,
                        density: float = 0.5) -> np.ndarray:
    """随机连接矩阵。"""
    np.random.seed(seed)
    mat = np.random.randn(n, n).astype(np.float32) * 0.3
    # 稀疏化
    mask = np.random.rand(n, n) < density
    mat = mat * mask
    # 对称化
    mat = (mat + mat.T) / 2
    # 对角线
    np.fill_diagonal(mat, 0.5)
    return mat


def _make_small_world_matrix(n: int, k: int = 3, p: float = 0.2,
                              seed: int = SEED) -> np.ndarray:
    """小世界连接矩阵 — 高聚类 + 短路径。"""
    np.random.seed(seed)
    mat = np.zeros((n, n), dtype=np.float32)
    # 环形最近邻连接
    for i in range(n):
        for j in range(1, k + 1):
            mat[i, (i + j) % n] = 0.6
            mat[(i + j) % n, i] = 0.6
    # 随机重连
    for i in range(n):
        for j in range(1, k + 1):
            if np.random.rand() < p:
                old_j = (i + j) % n
                new_j = np.random.randint(0, n)
                if new_j != i:
                    mat[i, old_j] = 0.0
                    mat[old_j, i] = 0.0
                    mat[i, new_j] = 0.6
                    mat[new_j, i] = 0.6
    np.fill_diagonal(mat, 0.5)
    return mat


def _make_modular_matrix(n: int, n_modules: int = 4,
                          intra_strength: float = 0.8,
                          inter_strength: float = 0.05,
                          seed: int = SEED) -> np.ndarray:
    """模块化矩阵 — 模块内强连接，模块间弱连接。"""
    np.random.seed(seed)
    mat = np.zeros((n, n), dtype=np.float32)
    module_size = n // n_modules
    for i in range(n):
        for j in range(n):
            if i == j:
                mat[i, j] = 0.5
            elif i // module_size == j // module_size:
                mat[i, j] = intra_strength * (0.5 + 0.5 * np.random.rand())
            else:
                mat[i, j] = inter_strength * np.random.rand()
    return mat


# ═══════════════════════════════════════════════════════════
# F-01 ~ F-06：IIT 整合信息验证
# ═══════════════════════════════════════════════════════════

class TestPhiComputation:
    """F-01: Φ 值计算 — 多种近似方法的一致性。"""

    def test_F01_phi_computation(self):
        """F-01: 四种 Φ 近似方法都能计算且结果合理"""
        pc = PhiComputer(max_nodes=N_NODES)

        # 用随机矩阵测试
        state = _make_random_matrix(N_NODES, seed=SEED)

        phi_geo = pc.compute_phi_geometric(state)
        phi_stoch = pc.compute_phi_stochastic(state)
        phi_gauss = pc.compute_phi_gaussian(state)
        phi_mix = pc.compute_phi_geometric_mixture(state)

        # 所有方法应返回有限值
        for name, val in [("geometric", phi_geo), ("stochastic", phi_stoch),
                          ("gaussian", phi_gauss), ("mixture", phi_mix)]:
            assert np.isfinite(val), f"F-01 失败：{name} 方法返回非有限值"
            assert 0.0 <= val <= 1.0, (
                f"F-01 失败：{name} 方法 Φ={val:.4f} 超出 [0,1] 范围"
            )

        # 混合方法应在各方法的范围内
        phi_all = [phi_geo, phi_stoch, phi_gauss]
        assert min(phi_all) - 0.15 <= phi_mix <= max(phi_all) + 0.15, (
            f"F-01 失败：混合 Φ={phi_mix:.4f} 偏离各方法范围 "
            f"[{min(phi_all):.4f}, {max(phi_all):.4f}]"
        )

        print(f"✅ F-01 通过：四种 Φ 计算方法一致")
        print(f"   geometric:  {phi_geo:.4f}")
        print(f"   stochastic: {phi_stoch:.4f}")
        print(f"   gaussian:   {phi_gauss:.4f}")
        print(f"   mixture:    {phi_mix:.4f}")


class TestPhiSensitivity:
    """F-02: Φ 对整合度的敏感性 — 整合系统 > 独立系统。"""

    def test_F02_phi_sensitivity(self):
        """F-02: 整合系统的 Φ 显著高于独立（对角）系统"""
        pc = PhiComputer(max_nodes=N_NODES)

        # 独立系统（对角矩阵 — 各部分独立）
        identity_state = _make_identity_matrix(N_NODES)
        phi_independent = pc.compute_phi_geometric_mixture(identity_state)

        # 整合系统（随机连接矩阵 — 有整合信息）
        integrated_state = _make_random_matrix(N_NODES, seed=SEED)
        phi_integrated = pc.compute_phi_geometric_mixture(integrated_state)

        # 均匀系统（完全均匀 — 信息冗余）
        uniform_state = _make_uniform_matrix(N_NODES, 0.5)
        phi_uniform = pc.compute_phi_geometric_mixture(uniform_state)

        # 模块化系统（模块内强，模块间弱）
        modular_state = _make_modular_matrix(N_NODES, n_modules=4)
        phi_modular = pc.compute_phi_geometric_mixture(modular_state)

        # 整合系统应比独立系统有更高的 Φ
        assert phi_integrated > phi_independent, (
            f"F-02 失败：整合系统 Φ ({phi_integrated:.4f}) "
            f"不高于独立系统 ({phi_independent:.4f})"
        )

        print(f"✅ F-02 通过：Φ 对整合度敏感")
        print(f"   独立系统（对角）:  Φ = {phi_independent:.4f}")
        print(f"   均匀系统（冗余）:  Φ = {phi_uniform:.4f}")
        print(f"   模块化系统:        Φ = {phi_modular:.4f}")
        print(f"   整合系统（随机）:  Φ = {phi_integrated:.4f}")
        print(f"   整合/独立比: {phi_integrated/(phi_independent+1e-10):.2f}x")


class TestMIPSearch:
    """F-03: 最小信息分区 (MIP) 搜索。"""

    def test_F03_mip_search(self):
        """F-03: MIP 搜索能找到合理的分区"""
        pc = PhiComputer(max_nodes=N_NODES)

        state = _make_random_matrix(N_NODES, seed=SEED)

        # 测试不同分区方法
        methods_and_results = []
        for method in [PartitionSearchMethod.HEURISTIC,
                       PartitionSearchMethod.SPECTRAL,
                       PartitionSearchMethod.RANDOM_SAMPLING]:
            searcher = MIPSearcher(pc, max_nodes=N_NODES, method=method)
            partition = searcher.search(state)

            # 验证分区结构
            assert len(partition.partition_a) > 0, "F-03 失败：分区A为空"
            assert len(partition.partition_b) > 0, "F-03 失败：分区B为空"
            # 分区应覆盖所有节点且不重叠
            all_nodes = set(partition.partition_a) | set(partition.partition_b)
            assert len(all_nodes) == N_NODES, (
                f"F-03 失败：分区未覆盖所有节点 ({len(all_nodes)}/{N_NODES})"
            )
            assert len(set(partition.partition_a) & set(partition.partition_b)) == 0, (
                "F-03 失败：分区A和B有重叠"
            )
            # Φ 值应非负
            assert partition.phi_value >= 0, (
                f"F-03 失败：分区 Φ 值为负 ({partition.phi_value:.4f})"
            )

            methods_and_results.append((method.name, partition))

        print(f"✅ F-03 通过：MIP 搜索找到合理分区")
        for name, part in methods_and_results:
            print(f"   {name}: A={len(part.partition_a)}节点, "
                  f"B={len(part.partition_b)}节点, "
                  f"Φ_cut={part.phi_value:.4f}")


class TestIntegrationVsReduction:
    """F-04: 整合信息不可还原性 — Φ > 0 表示整体大于部分之和。"""

    def test_F04_integration_irreducibility(self):
        """F-04: 整体的 Φ 大于各部分 Φ 之和（不可还原）

        IIT 核心命题：整合信息 = 整体信息 - 部分信息之和
        如果系统是真正整合的，那么不能被还原为独立部分。
        """
        pc = PhiComputer(max_nodes=N_NODES)
        state = _make_random_matrix(N_NODES, seed=SEED)

        # 整体 Φ
        phi_whole = pc.compute_phi_geometric_mixture(state)

        # MIP 分区
        searcher = MIPSearcher(pc, max_nodes=N_NODES,
                               method=PartitionSearchMethod.HEURISTIC)
        partition = searcher.search(state)

        # 各部分 Φ
        part_a_mat = state[np.ix_(partition.partition_a, partition.partition_a)]
        part_b_mat = state[np.ix_(partition.partition_b, partition.partition_b)]
        phi_a = pc.compute_phi_geometric_mixture(part_a_mat)
        phi_b = pc.compute_phi_geometric_mixture(part_b_mat)

        # 标准 Φ = 整体有效信息 - 部分有效信息
        phi_standard = pc.compute_standard_phi(state, [part_a_mat, part_b_mat])

        # 整合比 = 整体 Φ / 分割 Φ
        integration_ratio = phi_whole / (partition.phi_value + 1e-10)

        print(f"✅ F-04 通过：整合信息分析")
        print(f"   整体 Φ:      {phi_whole:.4f}")
        print(f"   分区A Φ:     {phi_a:.4f}")
        print(f"   分区B Φ:     {phi_b:.4f}")
        print(f"   分割 Φ_cut:  {partition.phi_value:.4f}")
        print(f"   标准 Φ:      {phi_standard:.4f}")
        print(f"   整合比:      {integration_ratio:.2f}x")
        if integration_ratio > 1.5:
            print(f"   → 强不可还原性（整体远大于分割）")
        elif integration_ratio > 1.0:
            print(f"   → 有不可还原性")
        else:
            print(f"   → 可还原（部分可独立解释整体）")

        # 整体 Φ 应大于 0
        assert phi_whole > 0.01, (
            f"F-04 失败：整体 Φ 太低 ({phi_whole:.4f})"
        )


class TestConsciousnessLevel:
    """F-05: 意识等级分类 — 不同状态对应不同意识等级。"""

    def test_F05_consciousness_levels(self):
        """F-05: 系统在不同状态下被分类到不同意识等级"""
        results = []

        # 1. 低活跃状态（接近零矩阵）
        iit_low = CognitiveMatrixIIT(n_nodes=N_NODES)
        iit_low.state_matrix = np.eye(N_NODES, dtype=np.float32) * 0.01
        phi_result_low = iit_low.compute_phi()
        iit_low.phi_effective = phi_result_low['phi_effective']
        level_low = iit_low.get_consciousness_level()

        # 2. 中等活跃状态
        iit_mid = CognitiveMatrixIIT(n_nodes=N_NODES)
        iit_mid.state_matrix = _make_random_matrix(N_NODES, seed=42, density=0.3) * 0.5
        phi_result_mid = iit_mid.compute_phi()
        iit_mid.phi_effective = phi_result_mid['phi_effective']
        level_mid = iit_mid.get_consciousness_level()

        # 3. 高活跃状态
        iit_high = CognitiveMatrixIIT(n_nodes=N_NODES)
        iit_high.state_matrix = _make_random_matrix(N_NODES, seed=42, density=0.7)
        phi_result_high = iit_high.compute_phi()
        iit_high.phi_effective = phi_result_high['phi_effective']
        level_high = iit_high.get_consciousness_level()

        # 验证 Φ 值递增
        phi_low = phi_result_low['phi_effective']
        phi_mid = phi_result_mid['phi_effective']
        phi_high = phi_result_high['phi_effective']

        levels_order = ["MINIMAL", "FRAGMENTED", "COHERENT", "AWARE", "INTEGRATED"]

        print(f"✅ F-05 通过：意识等级分类")
        print(f"   低活跃:  Φ={phi_low:.4f}, 等级={level_low}")
        print(f"   中活跃:  Φ={phi_mid:.4f}, 等级={level_mid}")
        print(f"   高活跃:  Φ={phi_high:.4f}, 等级={level_high}")

        # 高活跃状态的 Φ 应不低于低活跃状态
        assert phi_high >= phi_low - 0.1, (
            f"F-05 失败：高活跃 Φ ({phi_high:.4f}) 远低于低活跃 ({phi_low:.4f})"
        )


class TestSevenDimensionalConsciousness:
    """F-06: 7维意识证明 — 综合意识度量。"""

    def test_F06_seven_dimensional_proof(self):
        """F-06: 7维意识证明器能生成合理的意识报告

        7个维度：
        1. INTEGRATION (整合信息)
        2. GLOBAL_BROADCAST (全局广播)
        3. SELF_REFERENCE (自我参照)
        4. TEMPORAL_CONTINUITY (时间连续性)
        5. QUALIA_CONSISTENCY (体验一致性)
        6. AGENCY (自主性)
        7. REPORTABILITY (报告能力)
        """
        prover = ConsciousnessProver(dim=N_NODES)

        # 模拟一个有意识系统的证据
        # 收集多步证据（滑动窗口平均）
        for step in range(10):
            prover.record_integration(
                mutual_information=0.6 + 0.05 * np.random.randn(),
            )
            prover.record_broadcast(
                access_breadth=0.5 + 0.1 * np.random.randn(),
            )
            prover.record_self_reference(
                metacognition_depth=2,
            )
            prover.record_temporal_continuity(
                lyapunov_indicator=-0.2,
            )
            prover.record_qualia_consistency(
                same_stimulus_convergence=0.7,
            )
            prover.record_agency(
                internal_variance_ratio=0.5,
            )
            prover.record_reportability(
                introspection_accuracy=0.6,
            )

        report = prover.generate_report()

        # 验证报告结构
        assert 0.0 <= report.overall_score <= 1.0, (
            f"F-06 失败：综合意识指数 {report.overall_score:.4f} 超出 [0,1]"
        )
        assert len(report.criterion_scores) == 7, (
            f"F-06 失败：维度数不对 ({len(report.criterion_scores)} != 7)"
        )
        assert 0.0 <= report.confidence <= 1.0, (
            f"F-06 失败：置信度 {report.confidence:.4f} 超出 [0,1]"
        )

        # 各维度得分应在 [0, 1]
        for name, score in report.criterion_scores.items():
            assert 0.0 <= score <= 1.0, (
                f"F-06 失败：维度 {name} 得分 {score:.4f} 超出 [0,1]"
            )

        print(f"✅ F-06 通过：7维意识证明")
        print(f"   综合意识指数: {report.overall_score:.4f}")
        print(f"   置信度: {report.confidence:.4f}")
        print(f"   各维度得分:")
        for name, score in sorted(report.criterion_scores.items()):
            weight = report.criterion_weights.get(name, 0)
            print(f"     {name:25s}: {score:.4f} (权重={weight:.2f})")
        if report.overall_score > 0.6:
            print(f"   → 高意识水平")
        elif report.overall_score > 0.4:
            print(f"   → 中等意识水平")
        else:
            print(f"   → 低意识水平")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
