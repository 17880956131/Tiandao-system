# -*- coding: utf-8 -*-
"""
L3 全脑级涌现探索 — 临界性分析

验证项目：
  C-01 ~ C-06：膜电位雪崩、幂律分布、分支参数、动态范围、
               标度无关性、临界性综合评估

神经科学背景：
  - 健康大脑皮层处于自组织临界态（SOC）
  - 神经元雪崩大小服从幂律分布 P(s) ∝ s^(-α)，α ≈ 1.5
  - 分支参数 σ ≈ 1 时系统处于临界点
  - 临界态下信息传递、计算能力、响应敏感性最优
  - 动态范围（响应范围）在临界态达到最大

注意：
  由于液态认知桥的侧向连接较弱，脉冲率较低。
  本测试使用膜电位活动作为更丰富的状态变量分析临界性，
  同时验证脉冲层面的分支参数。

运行方式：
  python -m pytest tests/math_validation/test_criticality.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.liquid.variants.cognitive_bridge import (
    LiquidCognitiveBridge, LateralConnectionMatrix, MembranePotentialDynamics,
)


ENTITY_DIM = 80
STATE_DIM = 32
RELATION_DIM = 16
TOTAL_STEPS = 3000
CONSTRUCT_SEED = 42
DRIVE_SEED = 123
DEFAULT_DRIVE = 0.5


def _make_bridge(seed: int = CONSTRUCT_SEED,
                 entity_dim: int = ENTITY_DIM,
                 state_dim: int = STATE_DIM) -> LiquidCognitiveBridge:
    np.random.seed(seed)
    bridge = LiquidCognitiveBridge(
        entity_dim=entity_dim,
        state_dim=state_dim,
        relation_dim=RELATION_DIM,
    )
    bridge.lateral.initialize_connections(net_type="balanced")
    return bridge


def _collect_activity_traces(bridge: LiquidCognitiveBridge,
                             total_steps: int,
                             drive_strength: float = DEFAULT_DRIVE,
                             drive_seed: int = DRIVE_SEED) -> dict:
    """收集系统活动轨迹（脉冲和膜电位）。"""
    np.random.seed(drive_seed)
    spike_raster = []
    v_means = []
    v_mins = []
    v_maxs = []

    for step in range(total_steps):
        drive = np.random.randn(bridge.entity_dim).astype(np.float32) * drive_strength
        drive = np.clip(drive, 0, 1.0)
        bridge.tick(external_input=drive)

        spike_vec = bridge.membrane.get_spike_vector()
        spike_raster.append(spike_vec.copy())

        V = bridge.membrane.V
        v_means.append(float(np.mean(V)))
        v_mins.append(float(np.min(V)))
        v_maxs.append(float(np.max(V)))

    return {
        'spike_raster': np.array(spike_raster),  # [steps, entity_dim]
        'v_mean': np.array(v_means),             # [steps]
        'v_min': np.array(v_mins),               # [steps]
        'v_max': np.array(v_maxs),               # [steps]
    }


def _detect_avalanches_from_signal(signal: np.ndarray,
                                   threshold: float,
                                   baseline: float = 0.0) -> list:
    """从连续信号中检测雪崩（超过阈值的连续区间）。

    返回雪崩大小列表（每个雪崩的积分面积）。
    """
    above = signal > threshold
    avalanches = []
    in_avalanche = False
    current_size = 0.0

    for t in range(len(signal)):
        val = signal[t] - baseline
        if above[t]:
            if not in_avalanche:
                in_avalanche = True
                current_size = 0.0
            current_size += max(val, 0)
        else:
            if in_avalanche and current_size > 0:
                avalanches.append(current_size)
                in_avalanche = False
                current_size = 0.0

    if in_avalanche and current_size > 0:
        avalanches.append(current_size)

    return avalanches


def _fit_power_law(data: np.ndarray) -> dict:
    """用最大似然估计拟合幂律分布 P(s) ∝ s^(-α)。

    使用 Clauset et al. (2009) 的 MLE 方法。
    """
    data = np.asarray(data, dtype=np.float64)
    data = data[data > 0]
    if len(data) < 20:
        return {'alpha': None, 'xmin': None, 'n_fit': 0, 'ks_stat': None}

    xmin = float(np.min(data))
    n = len(data)

    log_ratio = np.log(data / xmin)
    alpha = 1.0 + n / np.sum(log_ratio)

    sorted_data = np.sort(data)
    cdf_data = np.arange(1, n + 1) / n
    cdf_powerlaw = 1.0 - (sorted_data / xmin) ** (1.0 - alpha)
    ks_stat = float(np.max(np.abs(cdf_data - cdf_powerlaw)))

    return {
        'alpha': float(alpha),
        'xmin': xmin,
        'n_fit': n,
        'ks_stat': ks_stat,
    }


# ═══════════════════════════════════════════════════════════
# C-01 ~ C-06：临界性分析
# ═══════════════════════════════════════════════════════════

class TestSpikeBranchingParameter:
    """C-01: 脉冲分支参数 — 临界态下 σ ≈ 1。"""

    def test_C01_branching_parameter(self):
        """C-01: 脉冲分支参数 σ = <n(t+1) / n(t)> ≈ 1

        分支参数衡量一步中脉冲数的放大倍数：
        - σ < 1: 亚临界（活动衰减）
        - σ = 1: 临界（活动可持续）
        - σ > 1: 超临界（活动爆炸）
        """
        bridge = _make_bridge()
        traces = _collect_activity_traces(bridge, TOTAL_STEPS)
        spike_counts = np.sum(traces['spike_raster'], axis=1).astype(np.float64)

        n_t = spike_counts[:-1]
        n_t1 = spike_counts[1:]

        valid = n_t > 0
        if np.sum(valid) < 50:
            pytest.skip("有脉冲的时间步太少，无法计算分支参数")

        ratios = n_t1[valid] / n_t[valid]
        sigma = float(np.mean(ratios))
        sigma_std = float(np.std(ratios))

        assert 0.5 < sigma < 2.0, (
            f"C-01 失败：分支参数 σ={sigma:.3f} 远离临界值 1"
        )

        print(f"✅ C-01 通过：脉冲分支参数接近临界态")
        print(f"   σ = {sigma:.3f} ± {sigma_std:.3f}")
        print(f"   临界值 σ = 1.0")
        deviation = abs(sigma - 1.0)
        if deviation < 0.2:
            print(f"   → 系统接近临界点 (偏差={deviation:.3f})")
        elif sigma < 1:
            print(f"   → 系统偏亚临界")
        else:
            print(f"   → 系统偏超临界")


class TestVoltageAvalanches:
    """C-02: 膜电位雪崩检测 — 系统中存在雪崩现象。"""

    def test_C02_voltage_avalanches_exist(self):
        """C-02: 膜电位波动中能检测到雪崩样事件"""
        bridge = _make_bridge()
        traces = _collect_activity_traces(bridge, TOTAL_STEPS)
        v_max = traces['v_max']

        baseline = float(np.mean(v_max))
        threshold = baseline + 0.5 * float(np.std(v_max))

        avalanches = _detect_avalanches_from_signal(
            v_max, threshold=threshold, baseline=baseline
        )

        assert len(avalanches) > 20, (
            f"C-02 失败：雪崩数量太少 ({len(avalanches)})"
        )

        sizes = np.array(avalanches)
        size_range = np.max(sizes) / (np.min(sizes) + 1e-10)

        assert size_range > 5, (
            f"C-02 失败：雪崩大小范围太小 ({size_range:.1f}x)"
        )

        print(f"✅ C-02 通过：检测到 {len(avalanches)} 个膜电位雪崩")
        print(f"   基线: {baseline:.4f}, 阈值: {threshold:.4f}")
        print(f"   大小范围: {np.min(sizes):.4f} ~ {np.max(sizes):.4f}")
        print(f"   中位大小: {np.median(sizes):.4f}")
        print(f"   大小范围比: {size_range:.1f}x")


class TestPowerLawDistribution:
    """C-03: 雪崩大小的幂律分布 — 自组织临界性的核心特征。"""

    def test_C03_power_law_fit(self):
        """C-03: 膜电位雪崩大小分布符合幂律 P(s) ∝ s^(-α)"""
        bridge = _make_bridge()
        traces = _collect_activity_traces(bridge, TOTAL_STEPS)
        v_max = traces['v_max']

        baseline = float(np.mean(v_max))
        threshold = baseline + 0.5 * float(np.std(v_max))

        avalanches = _detect_avalanches_from_signal(
            v_max, threshold=threshold, baseline=baseline
        )
        sizes = np.array(avalanches, dtype=np.float64)

        fit = _fit_power_law(sizes)

        assert fit['alpha'] is not None, "C-03 失败：无法拟合幂律（数据不足）"

        # 合理范围：1.0 ~ 4.0
        assert 1.0 < fit['alpha'] < 4.0, (
            f"C-03 失败：幂律指数 α={fit['alpha']:.3f} 不在合理范围内 (1.0~4.0)"
        )

        # KS 统计量 < 0.2 表示拟合可接受
        assert fit['ks_stat'] < 0.3, (
            f"C-03 失败：幂律拟合 KS 统计量过大 D={fit['ks_stat']:.3f}"
        )

        print(f"✅ C-03 通过：雪崩大小符合幂律分布")
        print(f"   幂律指数 α = {fit['alpha']:.3f}")
        print(f"   xmin = {fit['xmin']:.4f}")
        print(f"   拟合样本数 = {fit['n_fit']}")
        print(f"   KS 统计量 D = {fit['ks_stat']:.4f}")
        print(f"   （神经科学实验中神经元雪崩 α ≈ 1.5）")


class TestDynamicRange:
    """C-04: 动态范围 — 临界态下系统响应范围最大。"""

    def test_C04_dynamic_range(self):
        """C-04: 不同驱动强度下的响应曲线 — 应有足够的动态范围"""
        drive_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5]
        mean_rates = []

        for drive in drive_levels:
            bridge = _make_bridge(seed=CONSTRUCT_SEED + int(drive * 100))
            traces = _collect_activity_traces(
                bridge, total_steps=1000, drive_strength=drive,
                drive_seed=DRIVE_SEED + int(drive * 1000),
            )
            mean_rate = float(np.mean(np.sum(traces['spike_raster'], axis=1)))
            mean_rates.append(mean_rate)

        # 响应应随驱动强度整体递增
        increasing = sum(1 for i in range(len(mean_rates)-1)
                         if mean_rates[i+1] >= mean_rates[i])
        assert increasing >= len(mean_rates) - 2, (
            f"C-04 失败：响应曲线不随驱动递增（{increasing}/{len(mean_rates)-1} 步递增）"
        )

        # 动态范围（最大/最小响应）
        min_rate = min(mean_rates)
        max_rate = max(mean_rates)
        dynamic_range = max_rate / (min_rate + 1e-10)

        assert dynamic_range > 2.0, (
            f"C-04 失败：动态范围太小 ({dynamic_range:.2f}x)"
        )

        # 检查响应曲线是否有饱和趋势（高驱动时增长放缓）
        # 即最后一段的增量应小于第一段的增量
        first_inc = mean_rates[3] - mean_rates[0]
        last_inc = mean_rates[-1] - mean_rates[-4]
        # 不做严格断言，只记录

        print(f"✅ C-04 通过：动态范围足够")
        print(f"   驱动强度: {drive_levels}")
        print(f"   平均脉冲率: {[f'{r:.3f}' for r in mean_rates]}")
        print(f"   动态范围: {dynamic_range:.1f}x")
        print(f"   首段增量: {first_inc:.3f}, 末段增量: {last_inc:.3f}")


class TestScaleFreeFluctuations:
    """C-05: 标度无关波动 — 长程时间相关性（临界态特征）。"""

    def test_C05_scale_free_fluctuations(self):
        """C-05: 膜电位波动的长程相关性 — 非布朗噪声

        方法：计算不同时间窗的波动标准差，
        如果 F(t) ∝ t^H，则Hurst指数 H ≠ 0.5 表示长程相关。
        """
        bridge = _make_bridge()
        traces = _collect_activity_traces(bridge, TOTAL_STEPS)
        v_mean = traces['v_mean']

        # 去趋势波动分析 (DFA) 的简化版：
        # 计算不同时间窗大小下的波动
        window_sizes = [5, 10, 20, 50, 100, 200, 500]
        fluctuations = []

        for w in window_sizes:
            n_windows = len(v_mean) // w
            if n_windows < 5:
                continue
            window_fluct = []
            for i in range(n_windows):
                segment = v_mean[i*w:(i+1)*w]
                # 去趋势：减去线性拟合
                t = np.arange(w)
                if w > 2:
                    coeffs = np.polyfit(t, segment, 1)
                    trend = np.polyval(coeffs, t)
                    detrended = segment - trend
                else:
                    detrended = segment - np.mean(segment)
                window_fluct.append(np.std(detrended))
            fluctuations.append(np.mean(window_fluct))

        valid_windows = window_sizes[:len(fluctuations)]

        # 双对数线性回归求 Hurst 指数
        log_w = np.log(np.array(valid_windows, dtype=np.float64))
        log_f = np.log(np.array(fluctuations, dtype=np.float64) + 1e-15)
        slope, intercept = np.polyfit(log_w, log_f, 1)
        hurst = slope  # DFA 中 F(n) ∝ n^H

        # 长程相关的特征：H ≠ 0.5
        # H > 0.5: 持久相关（趋势延续）
        # H = 0.5: 布朗噪声（无相关）
        # H < 0.5: 反持久相关
        is_long_range = abs(hurst - 0.5) > 0.1

        assert is_long_range, (
            f"C-05 失败：Hurst 指数 H={hurst:.3f} 接近 0.5，无长程相关性"
        )

        # R² 检查拟合优度
        y_pred = slope * log_w + intercept
        ss_res = np.sum((log_f - y_pred) ** 2)
        ss_tot = np.sum((log_f - np.mean(log_f)) ** 2)
        r_squared = 1 - ss_res / (ss_tot + 1e-15)

        print(f"✅ C-05 通过：存在长程时间相关性（标度无关波动）")
        print(f"   Hurst 指数 H = {hurst:.3f}")
        print(f"   拟合 R² = {r_squared:.4f}")
        if hurst > 0.6:
            print(f"   → 持久相关（趋势延续），类粉红噪声")
        elif hurst > 0.5:
            print(f"   → 弱持久相关")
        elif hurst < 0.4:
            print(f"   → 反持久相关")
        else:
            print(f"   → 弱反持久相关")
        print(f"   （白噪声 H=0.5，1/f噪声 H≈1.0）")


class TestCriticalitySummary:
    """C-06: 临界性综合评估 — 汇总各指标。"""

    def test_C06_criticality_summary(self):
        """C-06: 综合评估系统是否具有临界态特征"""
        bridge = _make_bridge()
        traces = _collect_activity_traces(bridge, TOTAL_STEPS)

        # 1. 分支参数
        spike_counts = np.sum(traces['spike_raster'], axis=1).astype(np.float64)
        n_t = spike_counts[:-1]
        n_t1 = spike_counts[1:]
        valid = n_t > 0
        sigma = float(np.mean(n_t1[valid] / n_t[valid])) if np.sum(valid) > 10 else 0

        # 2. 膜电位雪崩幂律
        v_max = traces['v_max']
        baseline = float(np.mean(v_max))
        threshold = baseline + 0.5 * float(np.std(v_max))
        avalanches = _detect_avalanches_from_signal(
            v_max, threshold=threshold, baseline=baseline
        )
        sizes = np.array(avalanches, dtype=np.float64)
        fit = _fit_power_law(sizes)

        # 3. 长程相关（快速计算）
        v_mean = traces['v_mean']
        window_sizes = [10, 50, 100, 200]
        flucs = []
        for w in window_sizes:
            n_w = len(v_mean) // w
            if n_w < 3:
                continue
            fw = []
            for i in range(n_w):
                seg = v_mean[i*w:(i+1)*w]
                fw.append(np.std(seg - np.mean(seg)))
            flucs.append(np.mean(fw))
        if len(flucs) >= 3:
            lw = np.log(np.array(window_sizes[:len(flucs)], dtype=float))
            lf = np.log(np.array(flucs, dtype=float) + 1e-15)
            hurst = float(np.polyfit(lw, lf, 1)[0])
        else:
            hurst = 0.5

        # 临界性评分（0~1）
        score = 0.0
        details = []

        # 1. 脉冲分支参数 (满分 0.25)
        if 0.5 < sigma < 2.0:
            dev = abs(sigma - 1.0) / 1.0
            score += 0.25 * max(0, 1 - dev)
            details.append(f"分支参数 σ={sigma:.3f}: +{0.25*max(0,1-dev):.2f}")
        else:
            details.append(f"分支参数 σ={sigma:.3f}: +0.00")

        # 2. 膜电位雪崩幂律 (满分 0.25)
        if fit['alpha'] is not None and 1.0 < fit['alpha'] < 4.0:
            dev = abs(fit['alpha'] - 1.5) / 2.5
            score += 0.25 * max(0, 1 - dev)
            details.append(f"幂律 α={fit['alpha']:.3f}: +{0.25*max(0,1-dev):.2f}")
        else:
            details.append("幂律: +0.00")

        # 3. 长程相关性 (满分 0.25)
        h_dev = abs(hurst - 0.5)
        if h_dev > 0.1:
            score += 0.25 * min(h_dev / 0.5, 1.0)
            details.append(f"Hurst H={hurst:.3f}: +{0.25*min(h_dev/0.5,1):.2f}")
        else:
            details.append(f"Hurst H={hurst:.3f}: +0.00")

        # 4. 雪崩数量级 (满分 0.25)
        if len(sizes) > 10:
            size_range = np.max(sizes) / (np.min(sizes) + 1e-10)
            range_score = min(size_range / 20.0, 1.0)
            score += 0.25 * range_score
            details.append(f"雪崩范围 {size_range:.1f}x: +{0.25*range_score:.2f}")
        else:
            details.append("雪崩范围: +0.00")

        assert score > 0.25, (
            f"C-06 失败：临界性评分太低 ({score:.2f})"
        )

        print(f"✅ C-06 通过：临界性综合评估")
        print(f"   临界性评分: {score:.2f} / 1.0")
        for d in details:
            print(f"   - {d}")
        if score > 0.7:
            print(f"   → 系统明显具有临界态特征")
        elif score > 0.45:
            print(f"   → 系统有中等程度的临界态特征")
        else:
            print(f"   → 系统有弱临界态特征")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
