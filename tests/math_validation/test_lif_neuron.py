"""
LIF 神经元阵列 — 数学一致性验证

验证项目：
  L-01 ~ L-10：被动衰减、阶跃响应、阈值发放、不应期、复位、数值稳定性等

注意：此实现是基于脉冲输入的LIF（电流是脉冲形式输入的），不是直接电流注入。
      膜电位更新：V[t+1] = V[t] * exp(-dt/tau) + input_spikes[t] * refractory_mask

运行方式：
  python -m pytest tests/math_validation/test_lif_neuron.py -v
"""

import sys
import os
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.snn.component_set.variants.lif_neurons import LIFNeuronArray


TOL = 1e-5


# ═══════════════════════════════════════════════════════════
# L-01：被动膜电位衰减
# ═══════════════════════════════════════════════════════════

class TestPassiveDecay:
    """被动膜电位衰减（无输入、无发放）"""

    def test_L01_passive_decay_exponential(self):
        """L-01: 无输入时，膜电位指数衰减到0"""
        lif = LIFNeuronArray(num_neurons=1, tau=20.0, threshold=10.0, reset=0.0, dt=1.0)
        # 手动设置初始膜电位
        lif.membrane_potential = torch.ones(1, 1) * 5.0
        lif.refractory_counter = torch.zeros(1, 1)

        # 无输入脉冲
        input_spikes = torch.zeros(1, 1, 100)
        output_spikes, membrane_potentials = lif(input_spikes)

        # 取膜电位数据
        v = membrane_potentials[0, 0, :].numpy()

        # 检查指数性：log(V) 应该是线性的（在发放之前）
        # 前50个时间步（确保没有发放
        log_v = np.log(v[:50] + 1e-15)
        t_axis = np.arange(50)
        slope, intercept = np.polyfit(t_axis, log_v, 1)

        # 理论斜率 = -dt/tau = -1/20 = -0.05
        theoretical_slope = -1.0 / 20.0
        error = abs(slope - theoretical_slope) / abs(theoretical_slope)
        assert error < 0.05, f"被动衰减非指数: 斜率={slope:.4f}, 理论={theoretical_slope:.4f}, 误差={error*100:.1f}%"

    def test_L01b_decay_time_constant(self):
        """L-01b: 不同tau值的衰减速度正确"""
        taus = [10.0, 20.0, 50.0]
        slopes = []
        for tau in taus:
            lif = LIFNeuronArray(num_neurons=1, tau=tau, threshold=10.0, dt=1.0)
            lif.membrane_potential = torch.ones(1, 1) * 5.0
            lif.refractory_counter = torch.zeros(1, 1)
            inp = torch.zeros(1, 1, 50)
            _, mem = lif(inp)
            v = mem[0, 0, :].numpy()
            log_v = np.log(v[:30] + 1e-15)
            slope, _ = np.polyfit(np.arange(30), log_v, 1)
            slopes.append(slope)

        # tau越大，斜率越接近0（衰减越慢）
        for i in range(len(taus) - 1):
            assert slopes[i] < slopes[i + 1], \
                f"tau越大衰减应该越慢: tau={taus[i]}→slope={slopes[i]:.4f}, tau={taus[i+1]}→slope={slopes[i+1]:.4f}"


# ═══════════════════════════════════════════════════════════
# L-02：脉冲输入响应
# ═══════════════════════════════════════════════════════════

class TestPulseResponse:
    """脉冲输入下的膜电位响应"""

    def test_L02_single_pulse_response(self):
        """L-02: 单个输入脉冲使膜电位跳升1，然后指数衰减"""
        lif = LIFNeuronArray(num_neurons=1, tau=20.0, threshold=10.0, dt=1.0)

        # 单个脉冲在t=10
        inp = torch.zeros(1, 1, 50)
        inp[0, 0, 10] = 1.0

        _, mem = lif(inp)
        v = mem[0, 0, :].numpy()

        # t=10 时膜电位应该 = 1.0
        assert abs(v[10] - 1.0) < TOL, f"脉冲后膜电位应为1，实际={v[10]}"

        # 然后衰减：v[t+1] = v[t] * exp(-1/20)
        expected_v11 = v[10] * np.exp(-1.0 / 20.0)
        assert abs(v[11] - expected_v11) < TOL, \
            f"衰减不正确: v[11]={v[11]}, 预期={expected_v11}"

    def test_L02b_multiple_pulses_integration(self):
        """L-02b: 多个脉冲的时间积分（空间总和）"""
        lif = LIFNeuronArray(num_neurons=1, tau=100.0, threshold=100.0, dt=1.0)
        # tau很大，衰减很慢，近似线性积分

        inp = torch.zeros(1, 1, 20)
        inp[0, 0, 5] = 1.0
        inp[0, 0, 6] = 1.0
        inp[0, 0, 7] = 1.0

        _, mem = lif(inp)
        v = mem[0, 0, :].numpy()

        # 因为tau很大，三个脉冲后膜电位约为 ~3.0（因为只有少量衰减
        assert v[7] > 2.8, f"三个脉冲积分后膜电位应接近3，实际={v[7]}"


# ═══════════════════════════════════════════════════════════
# L-03 ~ L-06：阈值发放与复位
# ═══════════════════════════════════════════════════════════

class TestSpikingAndReset:
    """阈值发放与复位机制"""

    def test_L03_threshold_spiking(self):
        """L-03: 膜电位达到阈值时发放脉冲"""
        lif = LIFNeuronArray(num_neurons=1, tau=1000.0, threshold=1.0, reset=0.0, dt=1.0)

        # 连续输入脉冲，让膜电位累积超过阈值
        inp = torch.zeros(1, 1, 10)
        inp[0, 0, 0] = 0.5  # 0.5
        inp[0, 0, 1] = 0.6  # 约1.1 > 1.0，应该发放

        out_spikes, mem = lif(inp)
        spikes = out_spikes[0, 0, :].numpy()

        # t=1 时应该发放
        assert spikes[1] == 1.0, f"t=1时应该发放脉冲，但spikes[1]={spikes[1]}"

    def test_L06_reset_after_spike(self):
        """L-06: 发放后膜电位复位到 reset 值"""
        lif = LIFNeuronArray(num_neurons=1, tau=1000.0, threshold=1.0, reset=0.0, dt=1.0)

        inp = torch.zeros(1, 1, 10)
        inp[0, 0, 0] = 2.0  # 直接超过阈值

        out_spikes, mem = lif(inp)
        v = mem[0, 0, :].numpy()
        spikes = out_spikes[0, 0, :].numpy()

        # 发放后膜电位应该是reset值
        spike_time = np.where(spikes == 1)[0]
        if len(spike_time) > 0:
            t = spike_time[0]
            assert abs(v[t] - 0.0) < TOL, f"发放后膜电位应复位为0，实际={v[t]}"

    def test_L05_refractory_period(self):
        """L-05: 不应期内不再次发放"""
        lif = LIFNeuronArray(num_neurons=1, tau=1000.0, threshold=1.0,
                              reset=0.0, dt=1.0, refractory_period=5.0)

        # 强输入，确保每次都应该发放但不应期阻止重复发放
        inp = torch.ones(1, 1, 20) * 2.0  # 连续强输入

        out_spikes, _ = lif(inp)
        spikes = out_spikes[0, 0, :].numpy()

        # 发放间隔应该 >= refractory_period / dt = 5
        spike_times = np.where(spikes == 1)[0]
        if len(spike_times) >= 2:
            intervals = np.diff(spike_times)
            min_interval = intervals.min()
            assert min_interval >= 5, \
                f"发放间隔应≥5（不应期）: 最小间隔={min_interval}"


# ═══════════════════════════════════════════════════════════
# L-07：多神经元独立性
# ═══════════════════════════════════════════════════════════

class TestMultipleNeurons:
    """多神经元阵列的独立性"""

    def test_L07_multi_neuron_independence(self):
        """L-07: 阵列中各神经元独立演化，互不干扰"""
        num_neurons = 5
        lif = LIFNeuronArray(num_neurons=num_neurons, tau=20.0, threshold=10.0, dt=1.0)

        # 只给第0和第3个神经元输入
        inp = torch.zeros(1, num_neurons, 30)
        inp[0, 0, 5] = 1.0
        inp[0, 3, 10] = 1.0

        _, mem = lif(inp)

        # 神经元1, 2, 4 的膜电位应该始终为0
        for n in [1, 2, 4]:
            v_n = mem[0, n, :].numpy()
            assert np.all(v_n == 0.0), f"神经元{n}不应该有膜电位变化，但最大值={v_n.max()}"

        # 神经元0 和 3 的峰值时间正确
        assert mem[0, 0, 5] > 0, "神经元0在t=5应该有膜电位升高"


# ═══════════════════════════════════════════════════════════
# L-08：数值稳定性
# ═══════════════════════════════════════════════════════════

class TestNumericalStability:
    """长时间运行数值稳定性"""

    def test_L08_long_run_stability(self):
        """L-08: 长时间运行（1000步）数值稳定，无发散"""
        lif = LIFNeuronArray(num_neurons=10, tau=20.0, threshold=1.0, dt=1.0)

        # 随机输入
        torch.manual_seed(42)
        inp = torch.rand(1, 10, 1000) * 0.1

        out_spikes, mem = lif(inp)

        # 膜电位应该是有限值
        v_max = mem.abs().max().item()
        assert v_max < 10.0, f"膜电位发散: max|V| = {v_max}"

        # 脉冲数量合理
        total_spikes = out_spikes.sum().item()
        assert total_spikes >= 0, "脉冲数不能为负"
        assert total_spikes <= 10 * 1000, "脉冲数不能超过总时间×神经元数"

    def test_L09_dt_convergence(self):
        """L-09: 代码使用 exp(-dt/tau) 而非欧拉法 (1-dt/tau)，是精确解

        对于被动衰减 V' = -V/tau，精确解为 V(t) = V0 * exp(-t/tau)。
        代码的更新规则 V[t+1] = V[t] * exp(-dt/tau) 正是精确解，
        因此不同 dt 的结果应该几乎相同（误差 ~ 机器精度）。
        """
        tau = 20.0
        V0 = 5.0
        t_final = 10.0

        dts = [1.0, 0.5, 0.2]
        results = []
        for dt in dts:
            n_steps = int(t_final / dt)
            lif = LIFNeuronArray(num_neurons=1, tau=tau, threshold=100.0, dt=dt)
            lif.membrane_potential = torch.ones(1, 1) * V0
            lif.refractory_counter = torch.zeros(1, 1)
            inp = torch.zeros(1, 1, n_steps)
            _, mem = lif(inp)
            v_final = mem[0, 0, -1].item()
            results.append(v_final)

        v_theory = V0 * np.exp(-t_final / tau)

        # 所有dt的结果应该几乎相同，且接近理论值
        for dt, v in zip(dts, results):
            error = abs(v - v_theory)
            # exp(-dt/tau) 是精确解，误差应该极小
            assert error < 1e-5, f"dt={dt}: 精确解误差过大: v={v:.10f}, theory={v_theory:.10f}, error={error:.2e}"

        print(f"\n理论值: {v_theory:.10f}")
        for dt, v in zip(dts, results):
            print(f"dt={dt}: v={v:.10f}, error={abs(v-v_theory):.2e}")


# ═══════════════════════════════════════════════════════════
# 发放率-电流（f-I）曲线
# ═══════════════════════════════════════════════════════════

class TestFICurve:
    """发放率-电流曲线定性检验"""

    def test_L04_fi_curve_monotonic(self):
        """L-04: 输入越强，发放率越高（单调递增）"""
        input_rates = [0.05, 0.1, 0.2, 0.4]
        firing_rates = []

        for rate in input_rates:
            lif = LIFNeuronArray(num_neurons=1, tau=20.0, threshold=1.0, dt=1.0)
            torch.manual_seed(42)
            # 泊松脉冲输入近似：每个时间步以rate概率发放
            inp = (torch.rand(1, 1, 500) < rate).float()
            out_spikes, _ = lif(inp)
            fr = out_spikes.mean().item()
            firing_rates.append(fr)

        # 单调递增
        for i in range(len(firing_rates) - 1):
            assert firing_rates[i] <= firing_rates[i + 1], \
                f"f-I曲线非单调: rate={input_rates[i]}→fr={firing_rates[i]:.4f}, rate={input_rates[i+1]}→fr={firing_rates[i+1]:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
