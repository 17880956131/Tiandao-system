# -*- coding: utf-8 -*-
"""
L1 组件级数学验证 — 小脑 efference copy 自因/外因归因

验证项目：
  EC-01 ~ EC-06：默认关零回归、自因归因、外因归因、部分归因、
                 退化情形、归因快照

数学基础：
  - efference copy (Wolpert & Kawato 内部前向模型)
  - reafference(自因) = 前向模型预测分量
  - exafference(外因) = 实际感官 − 预测分量
  - 归因比例 = E_re / (E_re + E_ex + ε)

运行方式：
  python -m pytest tests/math_validation/test_cerebellum_efference_copy.py -v -s
"""

import sys
import os
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.cerebellum.cmac import CerebellumCMACController


INPUT_DIM = 16
OUTPUT_DIM = 16


def _make_cmac(enabled, eps=1e-6):
    cmac = CerebellumCMACController(
        input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
        tile_count=8, weight_count=32,
        efference_copy_enabled=enabled, efference_copy_eps=eps)
    cmac._initialized = True
    return cmac


def _set_weights_np(cmac, value):
    cmac._cmac_weights.data = torch.tensor(
        value, dtype=torch.float32, device=cmac._cmac_weights.device)


def _fill_constant(cmac, c):
    weights = np.zeros((32, OUTPUT_DIM), dtype=np.float32)
    weights[:] = c
    _set_weights_np(cmac, weights)


class TestDefaultOff:
    """EC-01: 默认关 — 返回零值且不改动内部状态。"""

    def test_EC01_disabled_returns_zero_result(self):
        cmac = _make_cmac(enabled=False)
        cmd = np.zeros(INPUT_DIM, dtype=np.float32)
        actual = np.ones(OUTPUT_DIM, dtype=np.float32)
        result = cmac.attribute_feedback(cmd, actual)
        assert result.enabled is False
        assert result.self_attribution == 0.0
        assert result.world_attribution == 0.0
        assert result.sensory_prediction_error == 0.0

    def test_EC01_disabled_does_not_touch_state(self):
        cmac = _make_cmac(enabled=False)
        cmd = np.zeros(INPUT_DIM, dtype=np.float32)
        actual = np.ones(OUTPUT_DIM, dtype=np.float32)
        cmac.attribute_feedback(cmd, actual)
        assert cmac._last_efference is None
        assert cmac._last_prediction is None
        assert cmac._error_history == []
        assert cmac._total_corrections == 0

    def test_EC01_disabled_snapshot_has_no_efference_keys(self):
        cmac = _make_cmac(enabled=False)
        snap = cmac.get_state_snapshot()
        assert "efference_copy_enabled" not in snap
        assert "self_attribution" not in snap


class TestSelfAttribution:
    """EC-02: 自因归因 — 预测==实际 → 几乎全自因。"""

    def test_EC02_self_attribution_near_one(self):
        cmac = _make_cmac(enabled=True)
        _fill_constant(cmac, 0.5)
        cmd = np.ones(INPUT_DIM, dtype=np.float32)
        actual = np.full(OUTPUT_DIM, 0.5, dtype=np.float32)
        result = cmac.attribute_feedback(cmd, actual)
        assert result.enabled is True
        assert result.self_attribution > 0.99
        assert result.world_attribution < 0.01
        np.testing.assert_allclose(result.exafference, 0.0, atol=1e-5)

    def test_EC02_exafference_equals_actual_minus_predicted(self):
        cmac = _make_cmac(enabled=True)
        _fill_constant(cmac, 0.5)
        cmd = np.ones(INPUT_DIM, dtype=np.float32)
        actual = np.full(OUTPUT_DIM, 0.7, dtype=np.float32)
        result = cmac.attribute_feedback(cmd, actual)
        np.testing.assert_allclose(result.reafference, result.predicted_sensory,
                                   atol=1e-6)
        np.testing.assert_allclose(
            result.exafference, actual - result.predicted_sensory, atol=1e-5)


class TestWorldAttribution:
    """EC-03: 外因归因 — 预测为 0、实际非 0 → 几乎全外因。"""

    def test_EC03_world_attribution_near_one(self):
        cmac = _make_cmac(enabled=True)
        _set_weights_np(cmac, np.zeros((32, OUTPUT_DIM), dtype=np.float32))
        cmd = np.ones(INPUT_DIM, dtype=np.float32)
        actual = np.ones(OUTPUT_DIM, dtype=np.float32)
        result = cmac.attribute_feedback(cmd, actual)
        assert result.self_attribution < 0.01
        assert result.world_attribution > 0.99
        np.testing.assert_allclose(result.reafference, 0.0, atol=1e-6)


class TestPartialAttribution:
    """EC-04: 部分归因 — 两分量都有 → 比例之和≈1。"""

    def test_EC04_partial_between_zero_and_one(self):
        cmac = _make_cmac(enabled=True)
        _fill_constant(cmac, 0.5)
        cmd = np.ones(INPUT_DIM, dtype=np.float32)
        actual = np.full(OUTPUT_DIM, 1.0, dtype=np.float32)
        result = cmac.attribute_feedback(cmd, actual)
        assert 0.0 < result.self_attribution < 1.0
        assert 0.0 < result.world_attribution < 1.0
        assert abs(
            result.self_attribution + result.world_attribution - 1.0) < 1e-6


class TestDegenerate:
    """EC-05: 退化情形 — 预测与实际均近 0 → 无归因。"""

    def test_EC05_no_signal_no_attribution(self):
        cmac = _make_cmac(enabled=True)
        _set_weights_np(cmac, np.zeros((32, OUTPUT_DIM), dtype=np.float32))
        cmd = np.zeros(INPUT_DIM, dtype=np.float32)
        actual = np.zeros(OUTPUT_DIM, dtype=np.float32)
        result = cmac.attribute_feedback(cmd, actual)
        assert result.self_attribution == 0.0
        assert result.world_attribution == 0.0
        assert result.sensory_prediction_error == 0.0


class TestSnapshot:
    """EC-06: 归因快照 — 启用后写入状态快照。"""

    def test_EC06_snapshot_includes_attribution_when_enabled(self):
        cmac = _make_cmac(enabled=True)
        _fill_constant(cmac, 0.5)
        cmd = np.ones(INPUT_DIM, dtype=np.float32)
        actual = np.full(OUTPUT_DIM, 0.5, dtype=np.float32)
        cmac.attribute_feedback(cmd, actual)
        snap = cmac.get_state_snapshot()
        assert snap["efference_copy_enabled"] is True
        assert "self_attribution" in snap
        assert "world_attribution" in snap
        assert "sensory_prediction_error" in snap

    def test_EC06_reset_clears_efference(self):
        cmac = _make_cmac(enabled=True)
        _fill_constant(cmac, 0.5)
        cmd = np.ones(INPUT_DIM, dtype=np.float32)
        actual = np.full(OUTPUT_DIM, 0.5, dtype=np.float32)
        cmac.attribute_feedback(cmd, actual)
        cmac.reset()
        assert cmac._last_efference is None
        snap = cmac.get_state_snapshot()
        assert "self_attribution" not in snap


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
