# -*- coding: utf-8 -*-
"""
L1 组件级数学验证 — 频率-电流编码器 FrequencyToCurrentEncoder

验证项目：
  F-01 ~ F-06：线性映射、输出截断、维度匹配（欠定/超定）、
              encode_from_dict 映射、增益和基线参数

数学定义：
  I_i(t) = gain * F_i(t) + baseline
  其中 gain = 2.0, baseline = 0.1
  输出截断到 [0.0, 5.0]

运行方式：
  python -m pytest tests/math_validation/test_frequency_encoder.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.snn.brain.fluid.orchestrator import FrequencyToCurrentEncoder


ENTITY_DIM = 16
GAIN = 2.0
BASELINE = 0.1


# ═══════════════════════════════════════════════════════════
# F-01 ~ F-06：频率-电流编码器验证
# ═══════════════════════════════════════════════════════════

class TestLinearMapping:
    """F-01: 线性映射正确性 — I = gain * F + baseline。"""

    def test_F01_linear_mapping_scalar(self):
        """F-01a: 单个频率值的线性映射"""
        encoder = FrequencyToCurrentEncoder(entity_dim=ENTITY_DIM, gain=GAIN, baseline=BASELINE)

        freq = np.array([0.5], dtype=np.float32)
        current = encoder.encode(freq)

        assert current.shape[0] == ENTITY_DIM
        assert current[0] == pytest.approx(GAIN * 0.5 + BASELINE, abs=1e-6)
        for i in range(1, ENTITY_DIM):
            assert current[i] == pytest.approx(BASELINE, abs=1e-6)

    def test_F01_linear_mapping_vector(self):
        """F-01b: 全维度频率向量的线性映射"""
        encoder = FrequencyToCurrentEncoder(entity_dim=ENTITY_DIM, gain=GAIN, baseline=BASELINE)

        freq = np.ones(ENTITY_DIM, dtype=np.float32) * 0.3
        current = encoder.encode(freq)

        expected = GAIN * freq + BASELINE
        np.testing.assert_allclose(current, expected, atol=1e-6)

    def test_F01_zero_input(self):
        """F-01c: 零频率输入应输出基线电流"""
        encoder = FrequencyToCurrentEncoder(entity_dim=ENTITY_DIM, gain=GAIN, baseline=BASELINE)

        freq = np.zeros(ENTITY_DIM, dtype=np.float32)
        current = encoder.encode(freq)

        np.testing.assert_allclose(current, np.full(ENTITY_DIM, BASELINE), atol=1e-6)

    def test_F01_gain_baseline_independent(self):
        """F-01d: 不同 gain/baseline 配置的正确性"""
        for gain, baseline in [(1.0, 0.0), (3.0, 0.5), (0.5, 0.2)]:
            encoder = FrequencyToCurrentEncoder(entity_dim=ENTITY_DIM, gain=gain, baseline=baseline)
            freq = np.array([1.0] + [0.0] * (ENTITY_DIM - 1), dtype=np.float32)
            current = encoder.encode(freq)
            assert current[0] == pytest.approx(gain * 1.0 + baseline, abs=1e-6)
            for i in range(1, ENTITY_DIM):
                assert current[i] == pytest.approx(baseline, abs=1e-6)


class TestOutputClipping:
    """F-02: 输出截断 — 输入过大/过小，输出被截断到 [0, 5]。"""

    def test_F02_lower_bound(self):
        """F-02a: 输出不小于 0"""
        encoder = FrequencyToCurrentEncoder(entity_dim=ENTITY_DIM, gain=GAIN, baseline=BASELINE)

        freq = np.full(ENTITY_DIM, -10.0, dtype=np.float32)
        current = encoder.encode(freq)

        assert np.all(current >= 0.0), f"输出低于 0: min={current.min():.4f}"

    def test_F02_upper_bound(self):
        """F-02b: 输出不大于 5"""
        encoder = FrequencyToCurrentEncoder(entity_dim=ENTITY_DIM, gain=GAIN, baseline=BASELINE)

        freq = np.full(ENTITY_DIM, 10.0, dtype=np.float32)
        current = encoder.encode(freq)

        assert np.all(current <= 5.0), f"输出超过 5: max={current.max():.4f}"

    def test_F02_boundary_values(self):
        """F-02c: 接近边界的值被正确截断"""
        encoder = FrequencyToCurrentEncoder(entity_dim=ENTITY_DIM, gain=GAIN, baseline=BASELINE)

        freq = np.array([-0.06, -0.04, 2.46, 2.44], dtype=np.float32)
        encoder.entity_dim = 4
        current = encoder.encode(freq)

        expected = np.clip(GAIN * freq + BASELINE, 0.0, 5.0)
        np.testing.assert_allclose(current, expected, atol=1e-6)


class TestDimensionUnderComplete:
    """F-03: 维度匹配-欠定 — 输入维度 < entity_dim 时的插值填充。"""

    def test_F03_under_complete_padding(self):
        """F-03a: 输入维度不足时，前N维直接赋值，后面对最后值做线性衰减填充"""
        encoder = FrequencyToCurrentEncoder(entity_dim=8, gain=1.0, baseline=0.0)

        freq = np.array([0.5, 1.0, 0.3], dtype=np.float32)
        current = encoder.encode(freq)

        assert current[0] == pytest.approx(0.5, abs=1e-6)
        assert current[1] == pytest.approx(1.0, abs=1e-6)
        assert current[2] == pytest.approx(0.3, abs=1e-6)
        for i in range(3, 8):
            assert current[i] >= 0.0
            assert current[i] <= 0.3

    def test_F03_single_dimension_input(self):
        """F-03b: 单维度输入时填充到满维度"""
        encoder = FrequencyToCurrentEncoder(entity_dim=8, gain=1.0, baseline=0.0)

        freq = np.array([0.8], dtype=np.float32)
        current = encoder.encode(freq)

        assert current[0] == pytest.approx(0.8, abs=1e-6)
        for i in range(1, 8):
            assert current[i] == pytest.approx(0.0, abs=1e-6)

    def test_F03_preserves_baseline_on_padding(self):
        """F-03c: 插值填充后基线仍然正确"""
        encoder = FrequencyToCurrentEncoder(entity_dim=8, gain=2.0, baseline=0.1)

        freq = np.array([0.5], dtype=np.float32)
        current = encoder.encode(freq)

        assert current[0] == pytest.approx(1.1, abs=1e-6)
        for i in range(1, 8):
            assert current[i] == pytest.approx(0.1, abs=1e-6)


class TestDimensionOverComplete:
    """F-04: 维度匹配-超定 — 输入维度 > entity_dim 时取前N维。"""

    def test_F04_over_complete_truncation(self):
        """F-04a: 超定输入被截断到 entity_dim"""
        encoder = FrequencyToCurrentEncoder(entity_dim=4, gain=1.0, baseline=0.0)

        freq = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        current = encoder.encode(freq)

        assert len(current) == 4
        np.testing.assert_allclose(current, np.array([0.1, 0.2, 0.3, 0.4]), atol=1e-6)

    def test_F04_large_input_truncation(self):
        """F-04b: 大幅超定输入的截断"""
        encoder = FrequencyToCurrentEncoder(entity_dim=4, gain=1.0, baseline=0.0)

        freq = np.arange(100, dtype=np.float32) * 0.01
        current = encoder.encode(freq)

        assert len(current) == 4
        np.testing.assert_allclose(current, freq[:4], atol=1e-6)


class TestEncodeFromDict:
    """F-05: encode_from_dict 映射 — freq_dict → 编码输出。"""

    def test_F05_encode_from_dict_full(self):
        """F-05a: 完整 dict 映射"""
        encoder = FrequencyToCurrentEncoder(entity_dim=16, gain=1.0, baseline=0.0)

        freq_dict = {
            "dominant_frequency": 1.0,
            "dominant_magnitude": 2.0,
            "energy_distribution": [0.1, 0.2, 0.3, 0.4, 0.5],
            "magnitudes": [0.6, 0.7, 0.8],
        }
        current = encoder.encode_from_dict(freq_dict)

        assert current[0] == pytest.approx(1.0, abs=1e-6)
        assert current[1] == pytest.approx(2.0, abs=1e-6)
        assert current[2] == pytest.approx(0.1, abs=1e-6)
        assert current[10] == pytest.approx(0.6, abs=1e-6)

    def test_F05_encode_from_dict_partial(self):
        """F-05b: 部分 dict 映射"""
        encoder = FrequencyToCurrentEncoder(entity_dim=16, gain=1.0, baseline=0.0)

        freq_dict = {
            "dominant_frequency": 0.8,
            "dominant_magnitude": 0.0,
        }
        current = encoder.encode_from_dict(freq_dict)

        assert current[0] == pytest.approx(0.8, abs=1e-6)
        assert current[1] == pytest.approx(0.0, abs=1e-6)

    def test_F05_encode_from_dict_idempotent(self):
        """F-05c: 相同输入多次调用结果一致"""
        encoder = FrequencyToCurrentEncoder(entity_dim=16, gain=1.0, baseline=0.0)

        freq_dict = {
            "dominant_frequency": 0.5,
            "energy_distribution": [0.1, 0.2],
            "magnitudes": [0.3],
        }
        c1 = encoder.encode_from_dict(freq_dict)
        c2 = encoder.encode_from_dict(freq_dict)

        np.testing.assert_allclose(c1, c2, atol=1e-6)


class TestGainBaseline:
    """F-06: 增益和基线参数的选择依据。"""

    def test_F06_default_parameters(self):
        """F-06a: 默认 gain=2.0, baseline=0.1 的工程意义"""
        encoder = FrequencyToCurrentEncoder(entity_dim=16)

        assert encoder.gain == 2.0
        assert encoder.baseline == 0.1

    def test_F06_baseline_provides_minimal_current(self):
        """F-06b: baseline 确保无频率输入时仍有基线电流"""
        encoder = FrequencyToCurrentEncoder(entity_dim=16, gain=2.0, baseline=0.1)

        freq = np.zeros(16, dtype=np.float32)
        current = encoder.encode(freq)

        np.testing.assert_allclose(current, np.full(16, 0.1), atol=1e-6)

    def test_F06_gain_amplification(self):
        """F-06c: gain 将典型频率范围 (~0.1-1.0) 映射到可用电流范围"""
        encoder = FrequencyToCurrentEncoder(entity_dim=16, gain=2.0, baseline=0.1)

        freq_lo = np.full(16, 0.1, dtype=np.float32)
        freq_hi = np.full(16, 1.0, dtype=np.float32)

        curr_lo = encoder.encode(freq_lo)
        curr_hi = encoder.encode(freq_hi)

        assert curr_lo[0] == pytest.approx(0.3, abs=1e-6)
        assert curr_hi[0] == pytest.approx(2.1, abs=1e-6)
        assert curr_hi[0] > curr_lo[0]

    def test_F06_clip_prevents_saturation(self):
        """F-06d: 裁剪防止电流值爆炸"""
        encoder = FrequencyToCurrentEncoder(entity_dim=4, gain=100.0, baseline=0.0)

        freq = np.array([0.1, 0.01, -0.01, 0.05], dtype=np.float32)
        current = encoder.encode(freq)

        assert np.all(current >= 0.0)
        assert np.all(current <= 5.0)
        assert current[0] == pytest.approx(5.0, abs=1e-6)
        assert current[2] == pytest.approx(0.0, abs=1e-6)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
