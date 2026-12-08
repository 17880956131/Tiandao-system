# -*- coding: utf-8 -*-
"""记忆系统关键路径测试"""

import sys
import os
import gc
import tempfile
import numpy as np
import pytest

_src = os.path.join(os.path.dirname(__file__), '..', 'src')
if _src not in sys.path:
    sys.path.insert(0, _src)


import logging
_logger = logging.getLogger(__name__)
def _cleanup_memmap(loader):
    loader._train_data = None
    loader._val_data = None
    del loader
    gc.collect()


def test_memmap_create():
    from tiandao.toolkit.memmap_data_loader import MemMapDataLoader, MemMapConfig
    tokens = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 100, dtype=np.uint16)
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, "test.bin")
    try:
        tokens.tofile(tmp_path)
        config = MemMapConfig(batch_size=2, max_length=8, stride=4)
        loader = MemMapDataLoader(config=config)
        info = loader.load(tmp_path)
        assert info['train_tokens'] == 900
        assert loader.is_loaded
        _cleanup_memmap(loader)
    finally:
        try:
            os.unlink(tmp_path)
            os.rmdir(tmp_dir)
        except OSError as e:
            _logger.debug("test_memmap_create 操作失败: %s", e)


def test_memmap_iter():
    from tiandao.toolkit.memmap_data_loader import MemMapDataLoader, MemMapConfig
    tokens = np.array(list(range(200)), dtype=np.uint16)
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, "test.bin")
    try:
        tokens.tofile(tmp_path)
        config = MemMapConfig(batch_size=2, max_length=8, stride=4)
        loader = MemMapDataLoader(config=config)
        loader.load(tmp_path)
        batches = list(loader.iter_batches())
        assert len(batches) > 0
        x, y = batches[0]
        assert x.shape == (2, 8)
        assert y.shape == (2, 8)
        _cleanup_memmap(loader)
    finally:
        try:
            os.unlink(tmp_path)
            os.rmdir(tmp_dir)
        except OSError as e:
            _logger.debug("test_memmap_iter 操作失败: %s", e)


def test_multipack_efficiency():
    from tiandao.toolkit.multipack_adapter import MultipackDataLoaderAdapter
    sequences = [
        np.array(list(range(np.random.randint(10, 50))), dtype=np.int64)
        for _ in range(100)
    ]
    adapter = MultipackDataLoaderAdapter(
        sequences, batch_max_length=512, batch_size=8,
    )
    metrics = adapter.estimate_efficiency()
    assert 'token_utilization' in metrics
    assert 0.0 <= metrics['token_utilization'] <= 1.0
