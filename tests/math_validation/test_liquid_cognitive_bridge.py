# -*- coding: utf-8 -*-
"""
L1 组件级数学验证 — 液态认知桥接 LiquidCognitiveBridge

验证项目：
  LGB-01 ~ LGB-08：横向连接传播、STDP更新、稳态调节、膜电位LIF精确解、
                 电流注入、Tick生命周期、发放率统计、权重有界性

数学背景：
  - 横向连接：lateral = W @ activation，分离兴奋/抑制通路
  - STDP：trace-based，每5步触发一次 stdp_update
  - 稳态：每50步触发一次 homeostasis，调节目标发放率
  - 膜电位：LIF精确解增量形式 ΔV = (I-V)*(1-decay) - A

运行方式：
  python -m pytest tests/math_validation/test_liquid_cognitive_bridge.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.liquid.variants.cognitive_bridge import (
    LateralConnectionMatrix, MembranePotentialDynamics, LiquidCognitiveBridge,
    DEFAULT_ENTITY_DIM, DEFAULT_STATE_DIM, DEFAULT_RELATION_DIM,
    LIF_THRESHOLD, LIF_TAU_M, LIF_TAU_REF,
)


ENTITY_DIM = 16
STATE_DIM = 32
RELATION_DIM = 8
SEED = 42


# ═══════════════════════════════════════════════════════════
# LGB-01 ~ LGB-03：横向连接矩阵验证
# ═══════════════════════════════════════════════════════════

class TestLateralPropagation:
    """LGB-01: 横向连接传播 — 验证侧向连接线性+裁剪。"""

    def test_LGB01_propagate_shape(self):
        """LGB-01a: 传播输出维度正确"""
        np.random.seed(SEED)
        lcm = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)

        activation = np.random.randn(ENTITY_DIM).astype(np.float32)
        result = lcm.propagate(activation)

        assert result.shape == (ENTITY_DIM,)
        assert result.dtype == np.float32

    def test_LGB01_propagate_bounds(self):
        """LGB-01b: 传播结果在 [-2, 2] 范围内"""
        np.random.seed(SEED)
        lcm = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)

        activation = np.random.randn(ENTITY_DIM).astype(np.float32) * 10.0
        result = lcm.propagate(activation)

        assert np.all(result >= -2.0), f"传播下界违反: min={result.min():.4f}"
        assert np.all(result <= 2.0), f"传播上界违反: max={result.max():.4f}"

    def test_LGB01_propagate_zero_input(self):
        """LGB-01c: 零激活输入应返回零"""
        np.random.seed(SEED)
        lcm = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)

        activation = np.zeros(ENTITY_DIM, dtype=np.float32)
        result = lcm.propagate(activation)

        np.testing.assert_allclose(result, 0.0, atol=1e-6)

    def test_LGB01_initialize_balanced(self):
        """LGB-01d: balanced 初始化产生正负混合权重"""
        np.random.seed(SEED)
        lcm = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)
        lcm.initialize_connections("balanced")

        stats = lcm.get_adjacency_stats()
        assert stats['pos_ratio'] > 0, "无正向连接"
        assert stats['neg_ratio'] > 0, "无负向连接"
        assert stats['sparsity'] < 0.99, "连接过于稀疏"


class TestSTDPUpdate:
    """LGB-02: STDP 更新 — 验证前/后trace衰减+权重更新。"""

    def test_LGB02_trace_decay_after_update(self):
        """LGB-02a: STDP 更新后 trace 正确衰减"""
        np.random.seed(SEED)
        lcm = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)

        pre_spikes = np.zeros(ENTITY_DIM, dtype=np.float32)
        pre_spikes[0] = 1.0
        post_spikes = np.zeros(ENTITY_DIM, dtype=np.float32)
        post_spikes[1] = 1.0

        lcm.stdp_update(pre_spikes, post_spikes, dt=1.0)

        decay_pre = np.exp(-1.0 / 20.0)
        assert lcm.pre_trace[0] == pytest.approx(decay_pre * 0 + 1.0, abs=1e-5)

    def test_LGB02_weight_bound_after_stdp(self):
        """LGB-02b: STDP 更新后权重在 [-1, 1] 范围"""
        np.random.seed(SEED)
        lcm = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)

        for _ in range(50):
            pre = (np.random.rand(ENTITY_DIM) < 0.3).astype(np.float32)
            post = (np.random.rand(ENTITY_DIM) < 0.3).astype(np.float32)
            lcm.stdp_update(pre, post)

        assert np.all(lcm.W_lateral >= -1.0), f"权重下界违反: {lcm.W_lateral.min():.4f}"
        assert np.all(lcm.W_lateral <= 1.0), f"权重上界违反: {lcm.W_lateral.max():.4f}"

    def test_LGB02_diagonal_zero_after_stdp(self):
        """LGB-02c: STDP 更新后对角线保持为零"""
        np.random.seed(SEED)
        lcm = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)

        for _ in range(20):
            pre = (np.random.rand(ENTITY_DIM) < 0.5).astype(np.float32)
            post = (np.random.rand(ENTITY_DIM) < 0.5).astype(np.float32)
            lcm.stdp_update(pre, post)

        diag = np.diag(lcm.W_lateral)
        np.testing.assert_allclose(diag, 0.0, atol=1e-8)

    def test_LGB02_stdp_lr_effect(self):
        """LGB-02d: STDP 学习率影响权重累积——lr越大累积越快"""
        np.random.seed(SEED)
        lcm_lo = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)
        lcm_lo.stdp_lr = 0.0001
        W_initial_lo = np.mean(np.abs(lcm_lo.W_lateral))

        np.random.seed(SEED)
        lcm_hi = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)
        lcm_hi.stdp_lr = 0.01
        W_initial_hi = np.mean(np.abs(lcm_hi.W_lateral))

        assert W_initial_lo == pytest.approx(W_initial_hi, abs=1e-6)

        pre = np.zeros(ENTITY_DIM, dtype=np.float32)
        pre[0] = 1.0
        pre[2] = 1.0
        post = np.zeros(ENTITY_DIM, dtype=np.float32)
        post[3] = 1.0

        for _ in range(50):
            lcm_lo.stdp_update(pre, post)
            lcm_hi.stdp_update(pre, post)

        dev_lo = np.mean(np.abs(lcm_lo.W_lateral)) - W_initial_lo
        dev_hi = np.mean(np.abs(lcm_hi.W_lateral)) - W_initial_hi

        assert abs(dev_hi) > abs(dev_lo), (
            f"高lr权重变化幅度({abs(dev_hi):.6f})应大于低lr({abs(dev_lo):.6f})"
        )


class TestHomeostasis:
    """LGB-03: 稳态调节 — 验证发放率目标调节。"""

    def test_LGB03_homeostasis_no_effect_no_history(self):
        """LGB-03a: 无激活历史时稳态不生效"""
        np.random.seed(SEED)
        lcm = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)
        W_before = lcm.W_lateral.copy()

        lcm.apply_homeostasis(target_rate=0.1, homeo_lr=0.001)

        np.testing.assert_allclose(W_before, lcm.W_lateral, atol=1e-8)

    def test_LGB03_homeostasis_with_history(self):
        """LGB-03b: 有激活历史时稳态正确调节权重"""
        np.random.seed(SEED)
        lcm = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)

        for _ in range(20):
            lcm.activation_history.append(np.full(ENTITY_DIM, 0.5, dtype=np.float32))

        W_before = lcm.W_lateral.copy()
        lcm.apply_homeostasis(target_rate=0.1, homeo_lr=0.001)

        assert not np.allclose(W_before, lcm.W_lateral, atol=1e-8)

    def test_LGB03_weight_stays_bounded_after_homeostasis(self):
        """LGB-03c: 稳态后权重保持在 [-1, 1]"""
        np.random.seed(SEED)
        lcm = LateralConnectionMatrix(entity_dim=ENTITY_DIM, relation_dim=RELATION_DIM)

        for _ in range(30):
            lcm.activation_history.append(np.random.rand(ENTITY_DIM).astype(np.float32))
        lcm.apply_homeostasis(target_rate=0.1, homeo_lr=0.01)

        assert np.all(lcm.W_lateral >= -1.0)
        assert np.all(lcm.W_lateral <= 1.0)


# ═══════════════════════════════════════════════════════════
# LGB-04 ~ LGB-05：膜电位动力学验证
# ═══════════════════════════════════════════════════════════

class TestMembraneLIF:
    """LGB-04: 膜电位LIF精确解 — 验证衰减+发放+不应期。"""

    def test_LGB04_passive_decay(self):
        """LGB-04a: 无电流输入时膜电位衰减"""
        np.random.seed(SEED)
        mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)

        mpd.V = np.full((ENTITY_DIM, STATE_DIM), 0.5, dtype=np.float32)
        mpd.synaptic_input = np.zeros((ENTITY_DIM, STATE_DIM), dtype=np.float32)

        spikes = mpd.step(dt=1.0)

        decay = np.exp(-1.0 / LIF_TAU_M)
        expected_v = 0.5 * decay

        assert np.mean(mpd.V) == pytest.approx(expected_v, abs=0.005)

    def test_LGB04_spiking_above_threshold(self):
        """LGB-04b: 膜电位超过阈值时产生脉冲"""
        np.random.seed(SEED)
        mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)

        mpd.V = np.full((ENTITY_DIM, STATE_DIM), LIF_THRESHOLD + 0.1, dtype=np.float32)
        mpd.synaptic_input = np.full((ENTITY_DIM, STATE_DIM), 0.5, dtype=np.float32)

        spikes = mpd.step(dt=1.0)

        assert np.sum(spikes) > 0, "阈值以上应产生脉冲"

    def test_LGB04_reset_after_spike(self):
        """LGB-04c: 脉冲后膜电位复位到 0"""
        np.random.seed(SEED)
        mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)

        mpd.V = np.full((ENTITY_DIM, STATE_DIM), LIF_THRESHOLD + 0.5, dtype=np.float32)
        mpd.synaptic_input = np.full((ENTITY_DIM, STATE_DIM), 0.5, dtype=np.float32)

        spikes = mpd.step(dt=1.0)
        spike_mask = spikes > 0

        assert np.all(mpd.V[spike_mask] == 0.0), "脉冲后膜电位应为 0"

    def test_LGB04_refractory_period(self):
        """LGB-04d: 不应期内不产生脉冲"""
        np.random.seed(SEED)
        mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)

        mpd.refractory[:] = int(LIF_TAU_REF)
        mpd.V = np.full((ENTITY_DIM, STATE_DIM), LIF_THRESHOLD + 1.0, dtype=np.float32)
        mpd.synaptic_input = np.full((ENTITY_DIM, STATE_DIM), 0.5, dtype=np.float32)

        spikes = mpd.step(dt=1.0)

        assert np.sum(spikes) == 0, "不应期内不应有脉冲"

    def test_LGB04_adaptation_current(self):
        """LGB-04e: 脉冲后适应电流增加"""
        np.random.seed(SEED)
        mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)

        mpd.V = np.full((ENTITY_DIM, STATE_DIM), LIF_THRESHOLD + 0.1, dtype=np.float32)
        mpd.synaptic_input = np.full((ENTITY_DIM, STATE_DIM), 0.5, dtype=np.float32)

        adapt_before = mpd.adaptation_current.copy()
        mpd.step(dt=1.0)

        assert np.sum(mpd.adaptation_current) > np.sum(adapt_before)


class TestCurrentInjection:
    """LGB-05: 电流注入 — 验证输入电流叠加。"""

    def test_LGB05_inject_current_1d(self):
        """LGB-05a: 1D 输入广播到所有 state_dim"""
        np.random.seed(SEED)
        mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)

        ext_input = np.arange(ENTITY_DIM, dtype=np.float32) * 0.1
        mpd.inject_current(ext_input)

        for i in range(ENTITY_DIM):
            assert np.allclose(mpd.synaptic_input[i, :], ext_input[i], atol=1e-6)

    def test_LGB05_inject_lateral_superposition(self):
        """LGB-05b: 侧向注入叠加到现有电流上"""
        np.random.seed(SEED)
        mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)

        mpd.inject_current(np.full(ENTITY_DIM, 0.5, dtype=np.float32))
        before = mpd.synaptic_input.copy()

        lateral = np.full(ENTITY_DIM, 1.0, dtype=np.float32)
        mpd.inject_lateral(lateral, scale=0.3)

        for i in range(ENTITY_DIM):
            assert mpd.synaptic_input[i, 0] > before[i, 0]

    def test_LGB05_synaptic_decay_after_step(self):
        """LGB-05c: step 后突触输入衰减"""
        np.random.seed(SEED)
        mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)

        mpd.inject_current(np.full(ENTITY_DIM, 1.0, dtype=np.float32))
        before = mpd.synaptic_input.copy()

        mpd.step(dt=1.0)

        assert np.mean(mpd.synaptic_input) < np.mean(before) * 0.97


# ═══════════════════════════════════════════════════════════
# LGB-06 ~ LGB-08：液态认知桥接总体验证
# ═══════════════════════════════════════════════════════════

class TestBridgeTick:
    """LGB-06: Tick 生命周期 — 验证完整 tick 流程。"""

    def test_LGB06_tick_returns_expected_keys(self):
        """LGB-06a: tick 返回所有预期字段"""
        np.random.seed(SEED)
        bridge = LiquidCognitiveBridge(
            entity_dim=ENTITY_DIM, state_dim=STATE_DIM, relation_dim=RELATION_DIM)

        result = bridge.tick(external_input=np.ones(ENTITY_DIM, dtype=np.float32) * 0.5)

        assert 'tick' in result
        assert 'spike_count' in result
        assert 'total_spikes' in result
        assert 'active_entities' in result
        assert 'lateral_mean' in result

    def test_LGB06_tick_increments_counter(self):
        """LGB-06b: tick 计数器递增"""
        np.random.seed(SEED)
        bridge = LiquidCognitiveBridge(
            entity_dim=ENTITY_DIM, state_dim=STATE_DIM, relation_dim=RELATION_DIM)

        t1 = bridge.tick(external_input=np.ones(ENTITY_DIM, dtype=np.float32) * 0.5)
        t2 = bridge.tick(external_input=np.ones(ENTITY_DIM, dtype=np.float32) * 0.5)

        assert int(t2['tick']) == int(t1['tick']) + 1

    def test_LGB06_tick_extracts_matrix_signal_when_no_input(self):
        """LGB-06c: 无外部输入时从绑定的认知矩阵提取信号"""
        np.random.seed(SEED)
        bridge = LiquidCognitiveBridge(
            entity_dim=ENTITY_DIM, state_dim=STATE_DIM, relation_dim=RELATION_DIM)

        result = bridge.tick()

        assert result['spike_count'] >= 0

    def test_LGB06_stable_under_sustained_input(self):
        """LGB-06d: 持续输入下系统保持稳定"""
        np.random.seed(SEED)
        bridge = LiquidCognitiveBridge(
            entity_dim=ENTITY_DIM, state_dim=STATE_DIM, relation_dim=RELATION_DIM)

        spike_counts = []
        for _ in range(100):
            result = bridge.tick(external_input=np.ones(ENTITY_DIM, dtype=np.float32) * 0.3)
            spike_counts.append(result['spike_count'])

        assert max(spike_counts) - min(spike_counts) < 50

    def test_LGB06_stable_under_random_input(self):
        """LGB-06e: 随机输入下总发放数有限"""
        np.random.seed(SEED)
        bridge = LiquidCognitiveBridge(
            entity_dim=ENTITY_DIM, state_dim=STATE_DIM, relation_dim=RELATION_DIM)

        for _ in range(100):
            bridge.tick(external_input=np.random.randn(ENTITY_DIM).astype(np.float32))

        assert bridge.membrane.total_spikes < 100000

    def test_LGB06_stdp_triggers_every_5_ticks(self):
        """LGB-06f: STDP 每 5 步触发一次"""
        np.random.seed(SEED)
        bridge = LiquidCognitiveBridge(
            entity_dim=ENTITY_DIM, state_dim=STATE_DIM, relation_dim=RELATION_DIM)

        W_initial = bridge.lateral.W_lateral.copy()

        for i in range(10):
            bridge.tick(external_input=np.ones(ENTITY_DIM, dtype=np.float32) * 0.5 * (i % 3 + 1))

        assert not np.allclose(W_initial, bridge.lateral.W_lateral, atol=1e-8)


class TestFiringRates:
    """LGB-07: 膜电位发放率 — 验证窗口统计。"""

    def test_LGB07_firing_rates_empty_no_error(self):
        """LGB-07a: 空栅格返回全零发放率"""
        np.random.seed(SEED)
        mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)

        rates = mpd.get_firing_rates(window=100)

        assert rates.shape == (ENTITY_DIM,)
        assert np.all(rates == 0.0)

    def test_LGB07_firing_rates_in_range(self):
        """LGB-07b: 发放率在 [0, 1] 范围"""
        np.random.seed(SEED)
        mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)

        for _ in range(50):
            mpd.inject_current(np.random.rand(ENTITY_DIM).astype(np.float32) * 2.0)
            mpd.step(dt=1.0)

        rates = mpd.get_firing_rates(window=50)

        assert np.all(rates >= 0.0)
        assert np.all(rates <= 1.0)

    def test_LGB07_firing_rates_monotonic_with_input(self):
        """LGB-07c: 输入电流越大发放率越高"""
        np.random.seed(SEED)

        def measure_rate(current_strength):
            mpd = MembranePotentialDynamics(entity_dim=ENTITY_DIM, state_dim=STATE_DIM)
            for _ in range(50):
                mpd.inject_current(np.full(ENTITY_DIM, current_strength, dtype=np.float32))
                mpd.step(dt=1.0)
            return np.mean(mpd.get_firing_rates(50))

        r_lo = measure_rate(0.3)
        r_hi = measure_rate(1.0)

        assert r_hi >= r_lo, f"强电流({r_hi:.4f})发放率应≥弱电流({r_lo:.4f})"


class TestWeightBounds:
    """LGB-08: 权重有界性 — STDP+稳态后权重在 [-1, 1] 范围。"""

    def test_LGB08_lateral_weights_bounded(self):
        """LGB-08a: 100步后横向连接权重仍在 [-1, 1]"""
        np.random.seed(SEED)
        bridge = LiquidCognitiveBridge(
            entity_dim=ENTITY_DIM, state_dim=STATE_DIM, relation_dim=RELATION_DIM)

        for i in range(100):
            bridge.tick(external_input=np.random.randn(ENTITY_DIM).astype(np.float32) * 0.5)

        assert np.all(bridge.lateral.W_lateral >= -1.0)
        assert np.all(bridge.lateral.W_lateral <= 1.0)

    def test_LGB08_diagonal_always_zero(self):
        """LGB-08b: 对角线连接始终为零"""
        np.random.seed(SEED)
        bridge = LiquidCognitiveBridge(
            entity_dim=ENTITY_DIM, state_dim=STATE_DIM, relation_dim=RELATION_DIM)

        for _ in range(50):
            bridge.tick(external_input=np.random.randn(ENTITY_DIM).astype(np.float32) * 0.5)

        np.testing.assert_allclose(np.diag(bridge.lateral.W_lateral), 0.0, atol=1e-8)

    def test_LGB08_get_adjacency_stats_valid(self):
        """LGB-08c: 连接统计返回有效值"""
        np.random.seed(SEED)
        bridge = LiquidCognitiveBridge(
            entity_dim=ENTITY_DIM, state_dim=STATE_DIM, relation_dim=RELATION_DIM)

        stats = bridge.lateral.get_adjacency_stats()

        assert -1.0 <= stats['mean'] <= 1.0
        assert 0.0 <= stats['max'] <= 1.0
        assert 0.0 <= stats['sparsity'] <= 1.0
        assert 0.0 <= stats['pos_ratio'] <= 1.0
        assert 0.0 <= stats['neg_ratio'] <= 1.0

    def test_LGB08_reset_restores_initial_state(self):
        """LGB-08d: reset 恢复到初始状态"""
        np.random.seed(SEED)
        bridge = LiquidCognitiveBridge(
            entity_dim=ENTITY_DIM, state_dim=STATE_DIM, relation_dim=RELATION_DIM)

        for _ in range(50):
            bridge.tick(external_input=np.ones(ENTITY_DIM, dtype=np.float32) * 0.5)

        bridge.reset()

        assert bridge._tick_count == 0
        assert bridge.membrane.total_spikes == 0
        assert len(bridge.membrane.spike_raster) == 0
        assert len(bridge._history) == 0


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
