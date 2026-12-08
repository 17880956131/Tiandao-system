# -*- coding: utf-8 -*-
"""speaker_centroid 机械模块的属性测试（property-based）。

借鉴 Lean 形式化验证范式：不靠个别用例"看起来对"，而是用 hypothesis
自动生成大量随机输入，对确定性机械不变量做可复现的硬验证。

覆盖不变量：
  1. 形状与 dtype 保持
  2. 组内均值精确归零（核心性质）
  3. 幂等性：去质心后再去一次结果不变
  4. 无副作用：不修改输入
  5. 确定性：同输入结果一致
  6. 单样本组归零
  7. 手工数值示例正确
  8. 非法输入抛 ValueError
"""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from common.L4_1_models.sensory.speaker_centroid import (
    group_means,
    remove_group_centroid,
)

# 有限 float32 元素，限定范围以控制 float32 累加误差
finite_float = st.floats(
    allow_nan=False, allow_infinity=False, width=32, min_value=-50.0, max_value=50.0
)


@st.composite
def embedding_with_labels(draw):
    n = draw(st.integers(min_value=1, max_value=30))
    d = draw(st.integers(min_value=1, max_value=8))
    g = draw(st.integers(min_value=1, max_value=min(5, n)))
    vocab = st.sampled_from(range(g))
    labels = np.array([draw(vocab) for _ in range(n)], dtype=np.int64)
    # 保证每个标签至少出现一次
    labels[:g] = np.arange(g)
    draw(st.randoms(use_true_random=False)).shuffle(labels)
    rows = [
        [draw(finite_float) for _ in range(d)] for _ in range(n)
    ]
    x = np.array(rows, dtype=np.float32)
    return x, labels


class TestRemoveGroupCentroid:
    @given(data=embedding_with_labels())
    @settings(max_examples=200, deadline=None)
    def test_shape_and_dtype_preserved(self, data):
        x, labels = data
        z = remove_group_centroid(x, labels)
        assert z.shape == x.shape
        assert z.dtype == x.dtype

    @given(data=embedding_with_labels())
    @settings(max_examples=200, deadline=None)
    def test_group_means_become_zero(self, data):
        x, labels = data
        z = remove_group_centroid(x, labels)
        for g in np.unique(labels):
            mean = z[labels == g].mean(axis=0)
            np.testing.assert_allclose(mean, np.zeros_like(mean), atol=1e-5, rtol=1e-5)

    @given(data=embedding_with_labels())
    @settings(max_examples=200, deadline=None)
    def test_idempotent(self, data):
        x, labels = data
        z1 = remove_group_centroid(x, labels)
        z2 = remove_group_centroid(z1, labels)
        np.testing.assert_allclose(z1, z2, atol=1e-5, rtol=1e-5)

    @given(data=embedding_with_labels())
    @settings(max_examples=200, deadline=None)
    def test_input_not_mutated(self, data):
        x, labels = data
        snapshot = x.copy()
        remove_group_centroid(x, labels)
        np.testing.assert_array_equal(x, snapshot)

    @given(data=embedding_with_labels())
    @settings(max_examples=100, deadline=None)
    def test_deterministic(self, data):
        x, labels = data
        z1 = remove_group_centroid(x, labels)
        z2 = remove_group_centroid(x, labels)
        np.testing.assert_array_equal(z1, z2)

    def test_single_sample_group_becomes_zero(self):
        x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        labels = np.array([0])
        z = remove_group_centroid(x, labels)
        np.testing.assert_array_equal(z, np.zeros_like(x))

    def test_known_numeric_example(self):
        # 两组：组0 两个样本，组1 一个样本
        x = np.array(
            [[2.0, 4.0], [4.0, 8.0], [10.0, 20.0]], dtype=np.float32
        )
        labels = np.array([0, 0, 1])
        z = remove_group_centroid(x, labels)
        # 组0 质心 = [3, 6]
        expected = np.array(
            [[-1.0, -2.0], [1.0, 2.0], [0.0, 0.0]], dtype=np.float32
        )
        np.testing.assert_allclose(z, expected, atol=1e-6)

    def test_string_labels_supported(self):
        x = np.array([[1.0, 1.0], [3.0, 3.0]], dtype=np.float32)
        labels = np.array(["a", "a"])
        z = remove_group_centroid(x, labels)
        # 两样本 [1,1]/[3,3] 质心为 [2,2]，相消后组内均值为 0
        np.testing.assert_allclose(
            z.mean(axis=0), np.zeros(2, dtype=np.float32), atol=1e-6
        )

    @pytest.mark.parametrize(
        "x,labels",
        [
            (np.zeros(3, dtype=np.float32), [0, 1, 2]),          # 一维
            (np.zeros((0, 2), dtype=np.float32), np.array([])),  # 空
            (np.zeros((2, 2), dtype=np.float32), [0]),           # 长度不匹配
        ],
    )
    def test_invalid_input_raises(self, x, labels):
        with pytest.raises(ValueError):
            remove_group_centroid(x, labels)

    def test_group_means_helper(self):
        x = np.array([[2.0, 4.0], [4.0, 8.0]], dtype=np.float32)
        labels = np.array([0, 0])
        means = group_means(x, labels)
        np.testing.assert_allclose(means[0], np.array([3.0, 6.0]), atol=1e-6)
