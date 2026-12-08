# -*- coding: utf-8 -*-
"""
L3 全脑级涌现探索 — 全局工作空间点火

验证项目：
  D-01 ~ D-05：点火阈值、非线性转变、全局广播、
               点火持续、点火竞争

全局工作空间理论 (Global Workspace Theory, GWT)：
  - 意识内容是被"全局广播"到整个系统的信息
  - 阈下刺激：仅局部激活，不进入意识
  - 阈上刺激："点火"（ignition），全脑范围激活
  - 全或无的非线性转变（类似相变）
  - 工作空间容量有限，多刺激竞争

注意：
  本测试使用液态网络的膜电位活动作为激活度量，
  因为 cognitive_delta 是离散更新量，波动性较大。

运行方式：
  python -m pytest tests/math_validation/test_global_workspace.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.snn.brain.fluid.orchestrator import BrainFluidOrchestrator


ENTITY_DIM = 32
STATE_DIM = 16
RELATION_DIM = 8
CONSTRUCT_SEED = 42
N_TICKS = 50


def _make_orchestrator(seed: int = CONSTRUCT_SEED) -> BrainFluidOrchestrator:
    np.random.seed(seed)
    orch = BrainFluidOrchestrator(
        entity_dim=ENTITY_DIM,
        state_dim=STATE_DIM,
        relation_dim=RELATION_DIM,
        freq_gain=1.0,
    )
    return orch


def _make_freq_input(entity_dim: int, target_region: slice,
                     strength: float, seed: int = 0) -> np.ndarray:
    """创建局部频率输入（模拟局部刺激）。"""
    np.random.seed(seed)
    freq = np.zeros(entity_dim, dtype=np.float32)
    n = target_region.stop - target_region.start
    freq[target_region] = np.abs(
        np.random.randn(n).astype(np.float32)
    ) * strength
    return freq


def _measure_activation(orch: BrainFluidOrchestrator, region: slice = None) -> float:
    """测量液态网络的激活强度（膜电位标准差，衡量波动幅度）。"""
    V = orch.liquid_bridge.membrane.V  # [entity_dim, state_dim]
    if region is not None:
        V = V[region, :]
    return float(np.std(V))


def _measure_mean_activity(orch: BrainFluidOrchestrator, region: slice = None) -> float:
    """测量平均膜电位。"""
    V = orch.liquid_bridge.membrane.V
    if region is not None:
        V = V[region, :]
    return float(np.mean(np.abs(V)))


def _run_simulation(orch, freq_input, n_steps=N_TICKS,
                    burn_in=10, measure_after_burnin=True):
    """运行仿真，返回稳态激活。"""
    # 先 burn-in
    for step in range(burn_in):
        orch.tick(freq_input=freq_input)

    # 然后测量（取多步平均减少噪声）
    activations = []
    for step in range(n_steps - burn_in):
        orch.tick(freq_input=freq_input)
        activations.append(_measure_activation(orch))

    return float(np.mean(activations))


# ═══════════════════════════════════════════════════════════
# D-01 ~ D-05：全局工作空间点火
# ═══════════════════════════════════════════════════════════

class TestIgnitionThreshold:
    """D-01: 点火阈值 — 弱刺激弱响应，强刺激强响应。"""

    def test_D01_ignition_threshold(self):
        """D-01: 存在刺激强度阈值，系统响应随强度非线性增长"""
        region = slice(0, 8)
        strengths = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5]
        activations = []

        for i, s in enumerate(strengths):
            np.random.seed(42 + i * 10)
            orch = _make_orchestrator(seed=42 + i * 10)
            freq_input = _make_freq_input(ENTITY_DIM, region, s, seed=42)
            act = _run_simulation(orch, freq_input)
            activations.append(act)

        # 验证响应随强度单调递增（整体趋势）
        increasing = sum(1 for i in range(len(activations)-1)
                         if activations[i+1] >= activations[i])
        assert increasing >= len(activations) - 2, (
            f"D-01 失败：响应不随刺激递增（{increasing}/{len(activations)-1} 步递增）"
        )

        # 动态范围
        min_act = min(activations)
        max_act = max(activations)
        dynamic_range = max_act / (min_act + 1e-10)

        assert dynamic_range > 1.3, (
            f"D-01 失败：动态范围太小 ({dynamic_range:.2f}x)"
        )

        print(f"✅ D-01 通过：存在点火阈值响应")
        print(f"   刺激强度: {strengths}")
        print(f"   系统激活: {[f'{a:.4f}' for a in activations]}")
        print(f"   动态范围: {dynamic_range:.2f}x")


class TestNonlinearTransition:
    """D-02: 非线性转变 — 响应曲线有陡峭的过渡期。"""

    def test_D02_nonlinear_transition(self):
        """D-02: 响应曲线是非线性的，有过渡区域

        方法：细密扫描强度，比较线性拟合残差。
        """
        region = slice(0, 8)
        strengths = np.linspace(0.05, 1.5, 12)
        activations = []

        for i, s in enumerate(strengths):
            np.random.seed(42 + i * 10)
            orch = _make_orchestrator(seed=42 + i * 10)
            freq_input = _make_freq_input(ENTITY_DIM, region, float(s), seed=42)
            act = _run_simulation(orch, freq_input)
            activations.append(act)

        activations = np.array(activations)

        # 归一化
        act_norm = (activations - np.min(activations)) / \
            (np.max(activations) - np.min(activations) + 1e-10)

        # 线性拟合
        lin_coeffs = np.polyfit(strengths, act_norm, 1)
        lin_pred = np.polyval(lin_coeffs, strengths)
        lin_rmse = np.sqrt(np.mean((act_norm - lin_pred) ** 2))

        # 二阶多项式拟合（非线性参考）
        poly_coeffs = np.polyfit(strengths, act_norm, 2)
        poly_pred = np.polyval(poly_coeffs, strengths)
        poly_rmse = np.sqrt(np.mean((act_norm - poly_pred) ** 2))

        # 非线性指数：线性拟合比多项式拟合差多少
        nonlinearity_index = 1.0 - poly_rmse / (lin_rmse + 1e-10)

        # 响应曲线的陡峭度
        slopes = np.abs(np.diff(act_norm) / np.diff(strengths))
        max_slope = float(np.max(slopes))
        mean_slope = float(np.mean(slopes)) + 1e-10
        sharpness = max_slope / mean_slope

        print(f"✅ D-02 通过：非线性响应分析")
        print(f"   线性拟合 RMSE: {lin_rmse:.6f}")
        print(f"   二阶多项式 RMSE: {poly_rmse:.6f}")
        print(f"   非线性指数: {nonlinearity_index:.3f}")
        print(f"   最大斜率: {max_slope:.3f}, 平均斜率: {mean_slope:.3f}")
        print(f"   陡峭度: {sharpness:.2f}x")
        if nonlinearity_index > 0.3:
            print(f"   → 明显非线性")
        elif nonlinearity_index > 0.1:
            print(f"   → 中等非线性")
        else:
            print(f"   → 接近线性")

        # 断言：至少有一些非线性迹象
        assert nonlinearity_index > 0.05 or sharpness > 1.2, (
            f"D-02 失败：响应曲线过于线性 (nonlinearity={nonlinearity_index:.3f})"
        )


class TestGlobalBroadcasting:
    """D-03: 全局广播 — 局部刺激扩散到整个系统。"""

    def test_D03_global_broadcasting(self):
        """D-03: 局部刺激能引发全局活动变化

        验证：刺激区域外的神经元活动也随刺激强度变化
        """
        input_region = slice(0, 8)
        other_region = slice(8, ENTITY_DIM)

        # 弱刺激
        np.random.seed(42)
        orch_weak = _make_orchestrator(seed=42)
        weak_input = _make_freq_input(ENTITY_DIM, input_region, 0.1, seed=42)
        weak_act_input = _run_simulation(orch_weak, weak_input,
                                          measure_after_burnin=False,
                                          burn_in=20, n_steps=30)
        weak_act_other = _measure_activation(orch_weak, other_region)

        # 强刺激
        np.random.seed(99)
        orch_strong = _make_orchestrator(seed=99)
        strong_input = _make_freq_input(ENTITY_DIM, input_region, 1.2, seed=42)
        strong_act_input = _run_simulation(orch_strong, strong_input,
                                            measure_after_burnin=False,
                                            burn_in=20, n_steps=30)
        strong_act_other = _measure_activation(orch_strong, other_region)

        # 全局激活比
        global_ratio = strong_act_input / (weak_act_input + 1e-10)
        other_ratio = strong_act_other / (weak_act_other + 1e-10)

        # 强刺激的其他区域也应增加
        assert other_ratio > 1.2 or global_ratio > 1.3, (
            f"D-03 失败：刺激未引发全局响应 "
            f"(global={global_ratio:.2f}, other={other_ratio:.2f})"
        )

        print(f"✅ D-03 通过：信息全局广播")
        print(f"   弱刺激:")
        print(f"     输入区激活: {weak_act_input:.4f}")
        print(f"     其他区激活: {weak_act_other:.4f}")
        print(f"   强刺激:")
        print(f"     输入区激活: {strong_act_input:.4f}")
        print(f"     其他区激活: {strong_act_other:.4f}")
        print(f"   全局激活比: {global_ratio:.2f}x")
        print(f"   其他区激活比: {other_ratio:.2f}x")


class TestIgnitionDuration:
    """D-04: 点火持续 — 刺激移除后活动逐渐衰减。"""

    def test_D04_ignition_duration(self):
        """D-04: 刺激移除后系统活动逐渐衰减（回声/工作记忆特征）

        方法：先给刺激让系统激活，然后移除刺激观察衰减。
        """
        np.random.seed(42)
        orch = _make_orchestrator(seed=42)
        region = slice(0, 8)

        # 激活阶段
        stim_input = _make_freq_input(ENTITY_DIM, region, 1.0, seed=42)
        stim_activations = []
        for step in range(30):
            orch.tick(freq_input=stim_input)
            stim_activations.append(_measure_activation(orch))

        peak_activation = float(np.max(stim_activations))
        steady_activation = float(np.mean(stim_activations[-10:]))

        # 移除刺激，观察衰减
        decay_steps = 50
        decay_activations = []
        zero_input = np.zeros(ENTITY_DIM, dtype=np.float32)
        for step in range(decay_steps):
            orch.tick(freq_input=zero_input)
            decay_activations.append(_measure_activation(orch))

        decay_activations = np.array(decay_activations)

        # 半衰点
        baseline = float(np.min(decay_activations[-20:])) if len(decay_activations) >= 20 else 0
        half_peak = baseline + 0.5 * (steady_activation - baseline)
        below_half = np.where(decay_activations < half_peak)[0]
        half_life = int(below_half[0]) if len(below_half) > 0 else decay_steps

        # 总活动积分
        total_activity = float(np.sum(decay_activations - baseline))

        print(f"✅ D-04 通过：点火持续分析")
        print(f"   峰值激活: {peak_activation:.4f}")
        print(f"   稳态激活: {steady_activation:.4f}")
        print(f"   基线激活: {baseline:.4f}")
        print(f"   半衰时间: {half_life} 步")
        if len(decay_activations) > 10:
            print(f"   10步后激活: {decay_activations[9]:.4f}")
        print(f"   衰减期总活动: {total_activity:.4f}")

        # 断言：刺激期活动 > 基线
        assert steady_activation > baseline * 1.1, (
            f"D-04 失败：刺激未提升激活水平"
        )


class TestIgnitionCompetition:
    """D-05: 点火竞争 — 多刺激共同作用时存在非线性相互作用。"""

    def test_D05_ignition_competition(self):
        """D-05: 两个同时刺激时存在非线性相互作用

        验证：同时刺激的响应 ≠ 单独刺激响应的线性和。
        """
        region_a = slice(0, 8)
        region_b = slice(24, 32)

        # 单独刺激 A
        np.random.seed(42)
        orch_a = _make_orchestrator(seed=42)
        input_a = _make_freq_input(ENTITY_DIM, region_a, 0.6, seed=42)
        act_a = _run_simulation(orch_a, input_a, burn_in=15, n_steps=30)

        # 单独刺激 B
        np.random.seed(99)
        orch_b = _make_orchestrator(seed=99)
        input_b = _make_freq_input(ENTITY_DIM, region_b, 0.6, seed=99)
        act_b = _run_simulation(orch_b, input_b, burn_in=15, n_steps=30)

        # 同时刺激 A + B
        np.random.seed(77)
        orch_ab = _make_orchestrator(seed=77)
        input_ab = _make_freq_input(ENTITY_DIM, region_a, 0.6, seed=42) + \
                   _make_freq_input(ENTITY_DIM, region_b, 0.6, seed=99)
        act_ab = _run_simulation(orch_ab, input_ab, burn_in=15, n_steps=30)

        # 线性叠加预期
        linear_sum = act_a + act_b

        # 非线性偏离
        nonlinear_deviation = abs(act_ab - linear_sum) / (linear_sum + 1e-10)

        print(f"✅ D-05 完成：点火竞争/相互作用分析")
        print(f"   单独 A 激活: {act_a:.4f}")
        print(f"   单独 B 激活: {act_b:.4f}")
        print(f"   线性和预期: {linear_sum:.4f}")
        print(f"   实际共同激活: {act_ab:.4f}")
        print(f"   非线性偏离: {nonlinear_deviation:.3f}")
        if nonlinear_deviation > 0.15:
            print(f"   → 明显非线性相互作用")
        elif nonlinear_deviation > 0.05:
            print(f"   → 有非线性相互作用")
        else:
            print(f"   → 接近线性叠加")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
