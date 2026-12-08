"""IncrementalPCA 增量主成分分析回归测试

覆盖：实例化、partial_fit、transform、维度正确
"""
import pytest
import torch
import numpy as np


def test_incremental_pca_import():
    from common.L4_1_models.liquid.variants.pca import IncrementalPCA
    assert IncrementalPCA is not None


def test_incremental_pca_instantiate():
    from common.L4_1_models.liquid.variants.pca import IncrementalPCA
    pca = IncrementalPCA(n_components=5)
    assert pca.n_components == 5
    assert pca.components_ is None


def test_incremental_pca_partial_fit():
    from common.L4_1_models.liquid.variants.pca import IncrementalPCA
    pca = IncrementalPCA(n_components=3)
    X = np.random.randn(20, 10).astype(np.float32)
    pca.partial_fit(X)
    assert pca.n_samples_seen_ == 20
    # components_应该被初始化
    assert pca.components_ is not None


def test_incremental_pca_transform_dim():
    from common.L4_1_models.liquid.variants.pca import IncrementalPCA
    pca = IncrementalPCA(n_components=3)
    X = np.random.randn(20, 10).astype(np.float32)
    pca.partial_fit(X)
    X_new = np.random.randn(5, 10).astype(np.float32)
    result = pca.transform(X_new)
    assert result.shape == (5, 3)
    assert not np.any(np.isnan(result))
