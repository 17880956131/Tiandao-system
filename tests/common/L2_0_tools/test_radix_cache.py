# -*- coding: utf-8 -*-
"""P0 记忆复用 radix+双货币 — 前缀树缓存 & 独立驱逐测试

对齐 FreeToken 的 radix_cache / hybrid_radix_cache:
  - 前缀树共享匹配 (prefix reuse)
  - KV 缓存 + 线性状态 双货币独立预算与驱逐
"""
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "src"))


def test_insert_and_get_kv():
    from common.L2_0_tools.radix_cache import RadixCache
    cache = RadixCache()
    cache.insert([1, 2, 3], kv=("k", "v"))
    assert cache.get([1, 2, 3]) == ("k", "v")


def test_get_miss_returns_none():
    from common.L2_0_tools.radix_cache import RadixCache
    cache = RadixCache()
    cache.insert([1, 2, 3], kv=("k", "v"))
    assert cache.get([1, 2]) is None
    assert cache.get([9, 9]) is None


def test_prefix_reuse_shares_single_chain():
    from common.L2_0_tools.radix_cache import RadixCache
    cache = RadixCache()
    cache.insert([1, 2], kv=("a", "a"))
    cache.insert([1, 2, 3], kv=("b", "b"))
    # token 1 → token 2 应共享唯一链
    node1 = cache._root.children[1]
    node2 = node1.children[2]
    assert node1.ref_count == 2
    assert node2.ref_count == 2
    # 深入后 token 3 为新节点
    assert 3 in node2.children


def test_insert_returns_terminal_node_and_reuse_does_not_duplicate():
    from common.L2_0_tools.radix_cache import RadixCache
    cache = RadixCache()
    n1 = cache.insert([5, 6], kv=("k", "v"), access_ts=1.0)
    n2 = cache.insert([5, 6], kv=("k2", "v2"), access_ts=2.0)
    # 复用同一终端节点，不新建重复链
    assert n1 is n2
    assert len(cache._root.children[5].children) == 1


def test_linear_state_stored_and_retrieved_independently():
    from common.L2_0_tools.radix_cache import RadixCache
    cache = RadixCache()
    cache.insert([1], kv=("k", "v"), linear_state="lin")
    assert cache.get([1], currency="kv") == ("k", "v")
    assert cache.get([1], currency="linear") == "lin"


def test_dual_currency_independent_eviction():
    from common.L2_0_tools.radix_cache import RadixCache
    cache = RadixCache(max_kv_currency=10, max_linear_currency=10)
    # A 更早访问, B 更晚 → KV 超预算时应驱逐较旧的 A
    cache.insert([1], kv=("ka", "va"), linear_state="la",
                 kv_cost=8, linear_cost=1, access_ts=1.0)
    cache.insert([2], kv=("kb", "vb"), linear_state="lb",
                 kv_cost=8, linear_cost=1, access_ts=2.0)

    assert cache.get([1], currency="kv") is None      # A 的 KV 被逐出
    assert cache.get([2], currency="kv") == ("kb", "vb")
    # 线性货币独立：两条都保留
    assert cache.get([1], currency="linear") == "la"
    assert cache.get([2], currency="linear") == "lb"


def test_linear_budget_pressure_evicts_only_linear():
    from common.L2_0_tools.radix_cache import RadixCache
    cache = RadixCache(max_kv_currency=100, max_linear_currency=10)
    cache.insert([1], kv=("ka", "va"), linear_state="la",
                 kv_cost=1, linear_cost=8, access_ts=1.0)
    cache.insert([2], kv=("kb", "vb"), linear_state="lb",
                 kv_cost=1, linear_cost=8, access_ts=2.0)
    # 线性超预算 → 驱逐较旧 A 的 linear
    assert cache.get([1], currency="linear") is None
    assert cache.get([2], currency="linear") == "lb"
    # KV 货币未被波及
    assert cache.get([1], currency="kv") == ("ka", "va")
    assert cache.get([2], currency="kv") == ("kb", "vb")


def test_evict_exposes_stats():
    from common.L2_0_tools.radix_cache import RadixCache
    cache = RadixCache(max_kv_currency=10, max_linear_currency=10)
    cache.insert([1], kv=("ka", "va"), kv_cost=8, access_ts=1.0)
    cache.insert([2], kv=("kb", "vb"), kv_cost=8, access_ts=2.0)
    stats = cache.get_stats()
    assert stats["kv_evictions"] >= 1
    assert stats["kv_used"] <= 10


def test_clear_resets_cache():
    from common.L2_0_tools.radix_cache import RadixCache
    cache = RadixCache()
    cache.insert([1, 2], kv=("k", "v"))
    cache.clear()
    assert len(cache) == 0
    assert cache.get([1, 2]) is None


def test_len_counts_nodes():
    from common.L2_0_tools.radix_cache import RadixCache
    cache = RadixCache()
    cache.insert([1, 2, 3])
    # 根 + token1 + token2 + token3 = 4
    assert len(cache) == 4


def test_create_kv_cache_radix_adapter():
    from common.L2_0_tools.kv_cache import create_kv_cache
    cache = create_kv_cache(radix=True)
    assert hasattr(cache, "update")
    assert hasattr(cache, "clear")
    assert hasattr(cache, "seq_len")
    assert hasattr(cache, "reuse")
    import numpy as np
    cache.update(np.zeros((4, 2)), np.zeros((4, 2)), prefix=[1, 2])
    assert cache.seq_len == 4
    assert cache.reuse([1, 2]) is True
    assert cache.reuse([9, 9]) is False
