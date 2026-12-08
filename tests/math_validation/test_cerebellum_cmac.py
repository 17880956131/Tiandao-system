# -*- coding: utf-8 -*-
"""
L1 组件级数学验证 — 小脑 CMAC 控制器 CerebellumCMACController

验证项目：
  CMAC-01 ~ CMAC-06：哈希映射、前向预测、误差修正、LMS学习、
                    权重裁剪、逆向预测

数学基础：
  - CMAC (Albus 1975): 颗粒细胞分块 → 哈希 → 加权求和
  - LMS 在线学习: Δw = η × error / tile_count
  - 权重裁剪: |w| > 5 → 缩放

运行方式：
  python -m pytest tests/math_validation/test_cerebellum_cmac.py -v -s
"""

import sys
import os
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.cerebellum.cmac import CerebellumCMACController, _hash_state


INPUT_DIM = 16
OUTPUT_DIM = 16
SEED = 42


def _get_weights_np(cmac):
    return cmac._cmac_weights.detach().cpu().numpy()


def _set_weights_np(cmac, value):
    cmac._cmac_weights.data = torch.tensor(value, dtype=torch.float32,
                                           device=cmac._cmac_weights.device)


class TestHashMapping:
    """CMAC-01: 哈希映射 — 状态→权重索引。"""

    def test_CMAC01_hash_deterministic(self):
        state = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        h1 = _hash_state(state, seed=0)
        h2 = _hash_state(state, seed=0)
        assert h1 == h2

    def test_CMAC01_hash_different_seeds_produce_different_indices(self):
        state = np.array([0.1, 0.2], dtype=np.float32)
        h1 = _hash_state(state, seed=0)
        h2 = _hash_state(state, seed=1)
        assert h1 != h2

    def test_CMAC01_hash_in_valid_range(self):
        for i in range(20):
            state = np.random.randn(4).astype(np.float32)
            h = _hash_state(state, seed=i)
            assert 0 <= h <= 255

    def test_CMAC01_hash_to_indices_valid(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
            tile_count=16, weight_count=64)
        cmac._initialized = True
        state = np.random.randn(INPUT_DIM).astype(np.float32)
        indices = cmac._hash_to_indices(state)
        assert len(indices) == 16
        for idx in indices:
            assert 0 <= idx < 64


class TestForwardPrediction:
    """CMAC-02: 前向预测 — 哈希加权平均。"""

    def test_CMAC02_forward_shape(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
            tile_count=8, weight_count=32)
        cmac._initialized = True
        state = np.random.randn(INPUT_DIM).astype(np.float32)
        pred = cmac._forward(state)
        assert pred.shape == (OUTPUT_DIM,)

    def test_CMAC02_zero_weights_produces_zero(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
            tile_count=8, weight_count=32)
        cmac._initialized = True
        _set_weights_np(cmac, np.zeros_like(_get_weights_np(cmac)))
        state = np.random.randn(INPUT_DIM).astype(np.float32)
        pred = cmac._forward(state)
        np.testing.assert_allclose(pred, 0.0, atol=1e-8)

    def test_CMAC02_nonzero_weights_produces_nonzero(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
            tile_count=8, weight_count=32)
        cmac._initialized = True
        _set_weights_np(cmac, np.full_like(_get_weights_np(cmac), 0.5))
        state = np.random.randn(INPUT_DIM).astype(np.float32)
        pred = cmac._forward(state)
        assert not np.allclose(pred, 0.0, atol=1e-8)


class TestErrorCorrection:
    """CMAC-03: 误差修正 — 攀爬纤维教学信号。"""

    def test_CMAC03_correct_shape(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        cmac._initialized = True
        target = np.ones(OUTPUT_DIM, dtype=np.float32)
        predicted = np.zeros(OUTPUT_DIM, dtype=np.float32)
        corrected = cmac._correct(target, predicted)
        assert corrected.shape == (OUTPUT_DIM,)

    def test_CMAC03_correct_moves_toward_target(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        cmac._initialized = True
        target = np.ones(OUTPUT_DIM, dtype=np.float32)
        predicted = np.zeros(OUTPUT_DIM, dtype=np.float32)
        corrected = cmac._correct(target, predicted)
        dist_before = np.linalg.norm(target - predicted)
        dist_after = np.linalg.norm(target - corrected)
        assert dist_after < dist_before

    def test_CMAC03_correct_zero_error_returns_copy(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        cmac._initialized = True
        target = np.ones(OUTPUT_DIM, dtype=np.float32)
        predicted = np.ones(OUTPUT_DIM, dtype=np.float32)
        corrected = cmac._correct(target, predicted)
        np.testing.assert_allclose(corrected, predicted, atol=1e-6)


class TestLMSLearning:
    """CMAC-04: LMS 学习 — 权重在线更新。"""

    def test_CMAC04_learn_modifies_weights(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
            learning_rate=0.1, tile_count=8, weight_count=64)
        cmac._initialized = True
        weights_before = _get_weights_np(cmac).copy()
        state = np.random.randn(INPUT_DIM).astype(np.float32)
        target = np.ones(OUTPUT_DIM, dtype=np.float32)
        actual = np.zeros(OUTPUT_DIM, dtype=np.float32)
        cmac._learn(state, target, actual)
        assert not np.allclose(weights_before, _get_weights_np(cmac), atol=1e-8)

    def test_CMAC04_zero_error_no_learning(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
            learning_rate=0.1, tile_count=8, weight_count=64)
        cmac._initialized = True
        weights_before = _get_weights_np(cmac).copy()
        state = np.random.randn(INPUT_DIM).astype(np.float32)
        target = np.ones(OUTPUT_DIM, dtype=np.float32)
        actual = np.ones(OUTPUT_DIM, dtype=np.float32)
        cmac._learn(state, target, actual)
        np.testing.assert_allclose(weights_before, _get_weights_np(cmac), atol=1e-8)

    def test_CMAC04_learning_rate_proportional(self):
        cmac_lo = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
            learning_rate=0.01, tile_count=8, weight_count=64)
        cmac_lo._initialized = True
        weights_lo_before = _get_weights_np(cmac_lo).copy()

        cmac_hi = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
            learning_rate=0.5, tile_count=8, weight_count=64)
        cmac_hi._initialized = True
        _set_weights_np(cmac_hi, weights_lo_before.copy())

        state = np.ones(INPUT_DIM, dtype=np.float32) * 0.1
        target = np.ones(OUTPUT_DIM, dtype=np.float32)
        actual = np.zeros(OUTPUT_DIM, dtype=np.float32)

        cmac_lo._learn(state, target, actual)
        cmac_hi._learn(state, target, actual)

        w_lo_after = _get_weights_np(cmac_lo)
        w_hi_after = _get_weights_np(cmac_hi)
        delta_lo = np.max(np.abs(w_lo_after - weights_lo_before))
        delta_hi = np.max(np.abs(w_hi_after - weights_lo_before))
        assert delta_hi > delta_lo


class TestWeightClipping:
    """CMAC-05: 权重裁剪 — |w| > 5 缩放。"""

    def test_CMAC05_clip_prevents_divergence(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
            learning_rate=1.0, tile_count=8, weight_count=64)
        cmac._initialized = True
        state = np.ones(INPUT_DIM, dtype=np.float32)
        target = np.ones(OUTPUT_DIM, dtype=np.float32) * 100.0
        actual = np.zeros(OUTPUT_DIM, dtype=np.float32)
        for _ in range(50):
            cmac._learn(state, target, actual)
        weights = _get_weights_np(cmac)
        norms = np.linalg.norm(weights, axis=1)
        assert np.all(norms <= 5.01)


class TestInversePrediction:
    """CMAC-06: 逆向预测 — 给定目标输出→预测最佳输入。"""

    def test_CMAC06_predict_inverse_shape(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        cmac._initialized = True
        target = np.random.randn(OUTPUT_DIM).astype(np.float32)
        current = np.random.randn(INPUT_DIM).astype(np.float32)
        best_input = cmac.predict_inverse(target, current)
        assert best_input.shape == (INPUT_DIM,)

    def test_CMAC06_predict_inverse_not_identical(self):
        cmac = CerebellumCMACController(
            input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
        cmac._initialized = True
        target = np.ones(OUTPUT_DIM, dtype=np.float32)
        current = np.zeros(INPUT_DIM, dtype=np.float32)
        best_input = cmac.predict_inverse(target, current)
        assert not np.allclose(best_input, current, atol=1e-8)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])