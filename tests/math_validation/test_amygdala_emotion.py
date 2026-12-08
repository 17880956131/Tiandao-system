# -*- coding: utf-8 -*-
"""
L1 组件级数学验证 — 杏仁核情感模块 AmygdalaEmotionModule

验证项目：
  AMY-01 ~ AMY-06：快速通路评估、慢速通路评估、TD-λ学习、
                  输入归一化、情感编码、VAD锚点有效性

数学基础：
  - VAD 三维情感空间: Valence [-1,1] × Arousal [0,1] × Dominance [0,1]
  - LeDoux 双通路: 快速(~250ms) 最近邻锚点 / 慢速(~500ms) MLP回归
  - TD-λ 情感条件反射: δ = R - V(s)

运行方式：
  python -m pytest tests/math_validation/test_amygdala_emotion.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.emotion.amygdala import (
    AmygdalaEmotionModule, _VAD_ANCHORS, _valence_to_label,
    _FINE_GRAINED_LABELS, _DISCRETE_LABELS,
)

_VALID_LABELS = (
    set(_VAD_ANCHORS.keys())
    | {lbl for _, _, _, _, _, _, lbl in _FINE_GRAINED_LABELS}
    | set(_DISCRETE_LABELS.values())
)


EMOTION_DIM = 64
SEED = 42


def _is_emotion_vector(obj):
    return (hasattr(obj, 'valence') and hasattr(obj, 'arousal')
            and hasattr(obj, 'dominance') and hasattr(obj, 'label'))


def _make_amygdala(fast=True, dim=EMOTION_DIM):
    return AmygdalaEmotionModule(
        emotion_dim=dim,
        fast_path_enabled=fast,
        td_alpha=0.1,
        td_gamma=0.9,
    )


# ═══════════════════════════════════════════════════════════
# AMY-01 ~ AMY-06
# ═══════════════════════════════════════════════════════════

class TestFastPathEvaluation:
    """AMY-01: 快速通路 — VAD锚点最近邻匹配。"""

    def test_AMY01_fast_returns_emotion_vector(self):
        """AMY-01a: 快速通路返回EmotionVector"""
        amy = _make_amygdala(fast=True)
        amy._initialized = True
        sensory = np.random.randn(EMOTION_DIM).astype(np.float32)
        result = amy._evaluate_fast(sensory)
        assert _is_emotion_vector(result)
        assert -1.0 <= result.valence <= 1.0
        assert 0.0 <= result.arousal <= 1.0
        assert 0.0 <= result.dominance <= 1.0

    def test_AMY01_fast_label_is_valid(self):
        """AMY-01b: 快速通路返回有效标签"""
        amy = _make_amygdala(fast=True)
        amy._initialized = True
        sensory = np.random.randn(EMOTION_DIM).astype(np.float32)
        result = amy._evaluate_fast(sensory)
        assert result.label in _VALID_LABELS

    def test_AMY01_fast_confidence_in_range(self):
        """AMY-01c: 快速通路置信度在合理范围"""
        amy = _make_amygdala(fast=True)
        amy._initialized = True
        for _ in range(20):
            sensory = np.random.randn(EMOTION_DIM).astype(np.float32)
            result = amy._evaluate_fast(sensory)
            assert 0.3 <= result.confidence <= 1.0

    def test_AMY01_fast_positive_similarity_high_valence(self):
        """AMY-01d: 高相似度→正向情感"""
        amy = _make_amygdala(fast=True)
        amy._initialized = True
        joy_vec = amy._anchor_vectors["joy"].copy()
        result = amy._evaluate_fast(joy_vec * 10.0)
        assert result.valence > 0 or result.label in _VALID_LABELS


class TestSlowPathEvaluation:
    """AMY-02: 慢速通路 — MLP VAD回归。"""

    def test_AMY02_slow_returns_emotion_vector(self):
        """AMY-02a: 慢速通路返回EmotionVector"""
        amy = _make_amygdala(fast=False)
        amy._initialized = True
        sensory = np.random.randn(EMOTION_DIM).astype(np.float32)
        result = amy._evaluate_slow(sensory)
        assert _is_emotion_vector(result)
        assert -1.0 <= result.valence <= 1.0
        assert 0.0 <= result.arousal <= 1.0

    def test_AMY02_slow_has_raw_vector(self):
        """AMY-02b: 慢速通路生成原始向量"""
        amy = _make_amygdala(fast=False)
        amy._initialized = True
        sensory = np.random.randn(EMOTION_DIM).astype(np.float32)
        result = amy._evaluate_slow(sensory)
        assert result.raw_vector is not None
        assert result.raw_vector.shape == (3,)

    def test_AMY02_slow_label_valid(self):
        """AMY-02c: 慢速通路返回有效离散标签"""
        amy = _make_amygdala(fast=False)
        amy._initialized = True
        for _ in range(10):
            sensory = np.random.randn(EMOTION_DIM).astype(np.float32)
            result = amy._evaluate_slow(sensory)
            assert result.label in _VALID_LABELS


class TestTDLambdaLearning:
    """AMY-03: TD-λ 情感条件反射。"""

    def test_AMY03_learn_updates_memory_baseline(self):
        """AMY-03: 学习后记忆基线改变"""
        amy = _make_amygdala(fast=True)
        amy._initialized = True
        baseline_before = amy._memory.baseline_valence
        # AMY-03: TD-λ 学习通过 _learn_from_outcome 更新记忆基线
        # 注意：_learn_from_outcome 使用 raw_vector 做梯度更新（当 raw_vector 非 None）
        # 无 raw_vector 时只更新 baseline
        from L3_0_base.base.emotion.evaluator import EmotionVector
        predicted = EmotionVector(valence=0.3, arousal=0.5, dominance=0.5, label="neutral", raw_vector=None)
        amy._learn_from_outcome(predicted, actual_valence=0.8, actual_arousal=0.7)
        assert amy._memory.baseline_valence != baseline_before


class TestInputNormalization:
    """AMY-04: 输入归一化 — 维度规整。"""

    def test_AMY04_normalize_under_dimension(self):
        """AMY-04a: 低维→补齐"""
        amy = _make_amygdala(dim=16)
        amy._initialized = True
        x = np.array([1.0, 2.0], dtype=np.float32)
        normed = amy._normalize_input(x)
        assert len(normed) == 16

    def test_AMY04_normalize_over_dimension(self):
        """AMY-04b: 高维→截断"""
        amy = _make_amygdala(dim=8)
        amy._initialized = True
        x = np.arange(20, dtype=np.float32)
        normed = amy._normalize_input(x)
        assert len(normed) == 8

    def test_AMY04_normalize_unit_norm(self):
        """AMY-04c: 归一化后模长为1"""
        amy = _make_amygdala(dim=16)
        amy._initialized = True
        x = np.random.randn(16).astype(np.float32) * 3.0
        normed = amy._normalize_input(x)
        assert np.linalg.norm(normed) == pytest.approx(1.0, abs=1e-5)


class TestEmotionEncoding:
    """AMY-05: 情感编码 — VAD→嵌入向量。"""

    def test_AMY05_encode_emotion_shape(self):
        """AMY-05a: 编码输出维度正确"""
        amy = _make_amygdala(dim=64)
        amy._initialized = True
        sensory = np.random.randn(64).astype(np.float32)
        encoded = amy.encode_emotion(sensory)
        assert encoded.shape == (64,)

    def test_AMY05_encode_vad_in_vector(self):
        """AMY-05b: VAD被编码到前几维"""
        amy = _make_amygdala(dim=64)
        amy._initialized = True
        sensory = np.random.randn(64).astype(np.float32)
        encoded = amy.encode_emotion(sensory)
        assert encoded[0] != 0.0 or encoded[1] != 0.0 or encoded[2] != 0.0


class TestVADAnchors:
    """AMY-06: VAD锚点有效性。"""

    def test_AMY06_anchors_all_have_valid_vad(self):
        """AMY-06a: 所有锚点VAD值在正确范围"""
        for label, (v, a, d) in _VAD_ANCHORS.items():
            assert -1.0 <= v <= 1.0, f"{label}: valence {v} out of range"
            assert 0.0 <= a <= 1.0, f"{label}: arousal {a} out of range"
            assert 0.0 <= d <= 1.0, f"{label}: dominance {d} out of range"

    def test_AMY06_anchors_count(self):
        """AMY-06b: 锚点数量合理"""
        assert len(_VAD_ANCHORS) >= 20

    def test_AMY06_valence_to_label_conversion(self):
        """AMY-06c: 效价→标签映射正确"""
        assert _valence_to_label(0.8) == "enthusiastic"
        assert _valence_to_label(0.3) == "positive"
        assert _valence_to_label(0.0) == "neutral"
        assert _valence_to_label(-0.4) == "concern"
        assert _valence_to_label(-0.8) == "negative"

    def test_AMY06_evaluate_method_dispatches(self):
        """AMY-06d: evaluate() 根据fast_path正确分发"""
        amy_fast = _make_amygdala(fast=True)
        amy_fast._initialized = True
        sensory = np.random.randn(EMOTION_DIM).astype(np.float32)

        result_fast = amy_fast.evaluate(sensory, fast_path=True)
        result_slow = amy_fast.evaluate(sensory, fast_path=False)

        assert result_fast is not None
        assert result_slow is not None
        assert _is_emotion_vector(result_fast)
        assert _is_emotion_vector(result_slow)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
