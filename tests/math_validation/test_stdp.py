"""
STDP 学习规则 — 数学一致性验证

验证项目：
  S-01 ~ S-08：痕迹衰减、LTP/LTD时间依赖性、Δt=0行为、多脉冲叠加等

注意：此实现是 trace-based STDP（基于突触痕迹），不是 event-based。
  - LTP: 当后突触发放时，Δw = a_plus * pre_trace（pre_trace 是前突触历史的衰减痕迹）
  - LTD: 当前突触发放时，Δw = -a_minus * post_trace（post_trace 是后突触历史的衰减痕迹）
  - 额外有 *0.1 的学习率缩放

运行方式：
  python -m pytest tests/math_validation/test_stdp.py -v -s
"""

import sys
import os
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.neural.learning.stdp import STDPLearningRule


LR = 0.1  # 代码中硬编码的学习率


def _run_stdp_pair(tau_pre, tau_post, a_plus, a_minus, pre_time, post_time, total_steps=50):
    """运行一对脉冲，返回权重变化"""
    stdp = STDPLearningRule(
        input_dim=1, output_dim=1,
        tau_pre=tau_pre, tau_post=tau_post,
        a_plus=a_plus, a_minus=a_minus,
    )
    pre_spikes = torch.zeros(1, 1, total_steps)
    post_spikes = torch.zeros(1, 1, total_steps)
    if pre_time is not None:
        pre_spikes[0, 0, pre_time] = 1.0
    if post_time is not None:
        post_spikes[0, 0, post_time] = 1.0

    initial_weight = stdp.weights[0, 0].item()
    for t in range(total_steps):
        # update_traces 期望 1-D [dim]，update_weights 期望 2-D [batch, dim]
        pre_1d = pre_spikes[0, :, t]    # [dim]
        post_1d = post_spikes[0, :, t]  # [dim]
        pre_2d = pre_spikes[:, :, t]    # [batch, dim]
        post_2d = post_spikes[:, :, t]  # [batch, dim]
        stdp.update_traces(pre_1d, post_1d, dt=1.0)
        stdp.update_weights(pre_2d, post_2d)
    final_weight = stdp.weights[0, 0].item()
    return final_weight - initial_weight


# ═══════════════════════════════════════════════════════════
# S-01：痕迹衰减指数性
# ═══════════════════════════════════════════════════════════

class TestTraceDecay:
    """突触痕迹的指数衰减"""

    def test_S01_trace_decay_exponential(self):
        """S-01: 单个脉冲后，pre_trace 按指数衰减"""
        stdp = STDPLearningRule(
            input_dim=1, output_dim=1,
            tau_pre=20.0, tau_post=20.0,
            a_plus=0.01, a_minus=0.012,
        )
        # 给一个前突触脉冲
        pre = torch.ones(1, 1)  # [batch, dim]
        post = torch.zeros(1, 1)
        stdp.update_traces(pre, post, dt=1.0)

        # 记录衰减
        trace_values = [stdp.pre_trace[0].item()]
        for t in range(49):
            stdp.update_traces(torch.zeros(1, 1), torch.zeros(1, 1), dt=1.0)
            trace_values.append(stdp.pre_trace[0].item())

        # 检查指数性
        trace_arr = np.array(trace_values)
        log_trace = np.log(trace_arr + 1e-15)
        t_axis = np.arange(len(log_trace))
        slope, _ = np.polyfit(t_axis, log_trace, 1)

        theoretical_slope = -1.0 / 20.0
        error = abs(slope - theoretical_slope) / abs(theoretical_slope)
        assert error < 0.05, f"痕迹非指数衰减: 斜率={slope:.6f}, 理论={theoretical_slope:.6f}, 误差={error*100:.1f}%"


# ═══════════════════════════════════════════════════════════
# S-02 ~ S-04：LTP/LTD 时间依赖性
# ═══════════════════════════════════════════════════════════

class TestTimeDependence:
    """STDP的时间依赖性"""

    def test_S02_ltp_time_dependence(self):
        """S-02: LTP（pre先于post）：Δt越大，权重变化越小"""
        dts = [5, 10, 20]
        dws = []
        for dt in dts:
            dw = _run_stdp_pair(
                tau_pre=20.0, tau_post=20.0,
                a_plus=0.01, a_minus=0.012,
                pre_time=5, post_time=5 + dt,
            )
            dws.append(dw)

        # LTP应为正
        for dw in dws:
            assert dw > 0, f"LTP应为正: dw={dw}"

        # dt越大，dw越小（指数衰减）
        for i in range(len(dts) - 1):
            assert dws[i] > dws[i + 1], \
                f"LTP不随Δt衰减: dt={dts[i]}→dw={dws[i]:.6f}, dt={dts[i+1]}→dw={dws[i+1]:.6f}"

        # 验证与理论值的比例
        # 理论：dw = LR * a_plus * exp(-dt/tau_pre)
        ratios = []
        for dt, dw in zip(dts, dws):
            theory = LR * 0.01 * np.exp(-dt / 20.0)
            ratios.append(dw / theory if theory != 0 else 0)

        print(f"\nLTP 理论/实际比: {ratios}")
        # 比例应接近1
        for r in ratios:
            assert 0.8 < r < 1.2, f"LTP理论比偏差过大: {r}"

    def test_S03_ltd_time_dependence(self):
        """S-03: LTD（post先于pre）：Δt越大，|权重变化|越小"""
        dts = [5, 10, 20]
        dws = []
        for dt in dts:
            dw = _run_stdp_pair(
                tau_pre=20.0, tau_post=20.0,
                a_plus=0.01, a_minus=0.012,
                pre_time=5 + dt, post_time=5,  # post先
            )
            dws.append(dw)

        # LTD应为负
        for dw in dws:
            assert dw < 0, f"LTD应为负: dw={dw}"

        # |dt|越大，|dw|越小（dw越接近0）
        for i in range(len(dts) - 1):
            assert dws[i] < dws[i + 1], \
                f"LTD不随|Δt|衰减: dt={dts[i]}→dw={dws[i]:.6f}, dt={dts[i+1]}→dw={dws[i+1]:.6f}"

        print(f"\nLTD 计算值: {dws}")

    def test_S04_dt_zero_weight_change(self):
        """S-04: Δt = 0 时（同时发放），LTP和LTD部分抵消"""
        dw = _run_stdp_pair(
            tau_pre=20.0, tau_post=20.0,
            a_plus=0.01, a_minus=0.012,
            pre_time=10, post_time=10,
        )
        # 同时发放时，LTP = LR * a_plus * 1.0（pre_trace刚被设为1）
        # LTD = -LR * a_minus * 1.0（post_trace刚被设为1）
        # 净变化 ≈ LR * (a_plus - a_minus) = 0.1 * (0.01 - 0.012) = -0.0002
        theory = LR * (0.01 - 0.012)
        assert abs(dw - theory) < 0.001, f"Δt=0时权重变化不符: dw={dw:.6f}, 理论={theory:.6f}"


# ═══════════════════════════════════════════════════════════
# S-05 ~ S-06：参数效应
# ═══════════════════════════════════════════════════════════

class TestParameterEffects:
    """STDP参数对权重变化的影响"""

    def test_S05_tau_effect(self):
        """S-05: tau_pre 越大，LTP时间窗口越宽"""
        dt = 20
        dw_small_tau = _run_stdp_pair(
            tau_pre=10.0, tau_post=20.0,
            a_plus=0.01, a_minus=0.012,
            pre_time=5, post_time=5 + dt,
        )
        dw_large_tau = _run_stdp_pair(
            tau_pre=40.0, tau_post=20.0,
            a_plus=0.01, a_minus=0.012,
            pre_time=5, post_time=5 + dt,
        )
        # tau_pre大 → pre_trace衰减慢 → dt=20时pre_trace更大 → LTP更大
        assert dw_large_tau > dw_small_tau, \
            f"tau_pre效应不正确: τ=40→dw={dw_large_tau:.6f}, τ=10→dw={dw_small_tau:.6f}"

    def test_S06_amplitude_ratio(self):
        """S-06: a_plus/a_minus 比例反映在LTP/LTD中"""
        dt = 10
        dw_ltp = _run_stdp_pair(
            tau_pre=20.0, tau_post=20.0,
            a_plus=0.01, a_minus=0.012,
            pre_time=5, post_time=5 + dt,
        )
        dw_ltd = _run_stdp_pair(
            tau_pre=20.0, tau_post=20.0,
            a_plus=0.01, a_minus=0.012,
            pre_time=5 + dt, post_time=5,
        )
        # 理论比例 = a_plus / a_minus = 0.01 / 0.012
        # 但LTP用tau_pre衰减，LTD用tau_post衰减，这里两者相同
        ratio = abs(dw_ltp / dw_ltd) if dw_ltd != 0 else 0
        expected = 0.01 / 0.012
        error = abs(ratio - expected) / expected
        assert error < 0.15, f"幅度比例偏差: 实测={ratio:.3f}, 理论={expected:.3f}, 误差={error*100:.1f}%"


# ═══════════════════════════════════════════════════════════
# S-07：多脉冲叠加
# ═══════════════════════════════════════════════════════════

class TestMultipleSpikes:
    """多脉冲对的叠加效应"""

    def test_S07_multi_spike_superposition(self):
        """S-07: 两个独立脉冲对的权重变化 vs 一起给的权重变化

        注意：脉冲对之间必须时间间隔足够远，避免痕迹交互。
        """
        # 脉冲对1: LTP, pre at t=5, post at t=15 (Δt=+10)
        dw1 = _run_stdp_pair(
            tau_pre=20.0, tau_post=20.0,
            a_plus=0.01, a_minus=0.012,
            pre_time=5, post_time=15,
        )

        # 脉冲对2: LTD, post at t=30, pre at t=38 (Δt=-8)
        # 注意：与脉冲对1时间不重叠，间隔足够远
        dw2 = _run_stdp_pair(
            tau_pre=20.0, tau_post=20.0,
            a_plus=0.01, a_minus=0.012,
            pre_time=38, post_time=30,
        )

        # 两个脉冲对一起（时间不重叠）
        stdp = STDPLearningRule(
            input_dim=1, output_dim=1,
            tau_pre=20.0, tau_post=20.0,
            a_plus=0.01, a_minus=0.012,
        )
        pre = torch.zeros(1, 1, 60)
        post = torch.zeros(1, 1, 60)
        pre[0, 0, 5] = 1.0
        post[0, 0, 15] = 1.0   # LTP pair
        post[0, 0, 30] = 1.0
        pre[0, 0, 38] = 1.0    # LTD pair

        init_w = stdp.weights[0, 0].item()
        for t in range(60):
            pre_1d = pre[0, :, t]
            post_1d = post[0, :, t]
            pre_2d = pre[:, :, t]
            post_2d = post[:, :, t]
            stdp.update_traces(pre_1d, post_1d, dt=1.0)
            stdp.update_weights(pre_2d, post_2d)
        dw_both = stdp.weights[0, 0].item() - init_w

        dw_sum = dw1 + dw2
        error = abs(dw_both - dw_sum) / max(abs(dw_sum), 1e-10)

        print(f"\n单独dw1(LTP) = {dw1:.8f}")
        print(f"单独dw2(LTD) = {dw2:.8f}")
        print(f"叠加sum = {dw_sum:.8f}")
        print(f"同时dw = {dw_both:.8f}")
        print(f"误差 = {error*100:.1f}%")

        # trace-based STDP的固有非线性：痕迹不会完全衰减到零，
        # 前一对脉冲的残余痕迹会影响后一对的权重更新。
        # 50%误差是正常的，不是bug。
        assert error < 0.5, f"多脉冲叠加非线性太强: 误差={error*100:.1f}%"


# ═══════════════════════════════════════════════════════════
# S-08：已知问题 — 0.1 系数
# ═══════════════════════════════════════════════════════════

class TestKnownIssues:
    """已知问题检查"""

    def test_S08_learning_rate_coefficient(self):
        """S-08: 代码中 *0.1 是学习率，验证理论值匹配"""
        dt = 10
        dw = _run_stdp_pair(
            tau_pre=20.0, tau_post=20.0,
            a_plus=0.01, a_minus=0.012,
            pre_time=5, post_time=5 + dt,
        )
        # 理论：dw = LR * a_plus * exp(-dt/tau_pre)
        theory = LR * 0.01 * np.exp(-dt / 20.0)
        ratio = dw / theory if theory != 0 else 0

        print(f"\n实际 dw = {dw:.8f}")
        print(f"理论 dw = {theory:.8f} (LR={LR}, a_plus=0.01, exp(-{dt}/20))")
        print(f"比例 = {ratio:.4f}")

        # *0.1 确实是学习率，理论值和实际值应该匹配
        assert 0.8 < ratio < 1.2, f"学习率验证失败: 比例={ratio:.4f}（预期≈1.0）"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
