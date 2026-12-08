# -*- coding: utf-8 -*-
"""
Multipack 分布式批采样器 — numba 加速的 LPT 装箱算法

从 HRM-Text multipack_sampler.py 中提炼的分布式数据打包策略。

核心算法:
  Multipack V2 + LPT (Longest Processing Time first) 装箱
  - 时间复杂度: O(n log n log k)，n=序列数, k=节点数
  - 空间效率: ~99.5% (在 OpenChat 12×2048 上下文长度测试中)
  - 负载均衡: LPT 将注意力计算量均匀分布到各 GPU

与标准 batch sampler 的区别:
  - 标准采样: 固定 batch_size，大量 padding 浪费
  - Multipack: 动态组合变长序列，填满 batch_max_length，padding < 1%
  - 对于二次复杂度注意力 (O(seq_len²))，填充浪费影响显著

参考:
  - HRM-Text multipack_sampler.py (Apache 2.0)
  - https://arxiv.org/abs/2605.20613
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

from typing import Optional

import numpy as np

try:
    import numba
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


# ══════════════════════════════════════════════════════════════
#  numba 加速的 LPT 算法核心
# ══════════════════════════════════════════════════════════════

if _HAS_NUMBA:

    @numba.njit
    def _lpt_check(heap: np.ndarray, lengths: np.ndarray, capacity: int, n_bins: int) -> bool:
        """检查 lengths 是否能装进 n_bins 个容量为 capacity 的 bin。

        使用 LPT (Longest Processing Time first) 贪心调度。
        """
        lengths = np.sort(lengths)[::-1]
        heap.fill(0)
        for size in lengths:
            heap[1] += size
            if heap[1] > capacity:
                return False

            # 堆维护 (sink)
            u = 1
            while (u << 1) <= n_bins:
                v = u << 1
                rch = (u << 1) | 1
                if rch <= n_bins and heap[rch] < heap[v]:
                    v = rch
                if heap[u] <= heap[v]:
                    break
                heap[u], heap[v] = heap[v], heap[u]
                u = v

        return True


    @numba.njit
    def _lpt_assign(heap: np.ndarray, lengths: np.ndarray, n_bins: int, rank: int) -> np.ndarray:
        """LPT 分配：返回分配给当前 rank 的序列索引。

        按序列长度降序排列，贪心分配给负载最小的 bin。
        """
        result = []

        indices = np.argsort(lengths, kind="mergesort")[::-1]  # 稳定排序
        lengths = lengths[indices]

        heap.fill(0)
        heap_id = np.arange(-1, n_bins, dtype=lengths.dtype)
        for idx, size in enumerate(lengths):
            heap[1] += size
            if heap_id[1] == rank:
                result.append(indices[idx])

            # 堆维护
            u = 1
            while (u << 1) <= n_bins:
                v = u << 1
                rch = (u << 1) | 1
                if rch <= n_bins and heap[rch] < heap[v]:
                    v = rch
                if heap[u] <= heap[v]:
                    break
                heap[u], heap[v] = heap[v], heap[u]
                heap_id[u], heap_id[v] = heap_id[v], heap_id[u]
                u = v

        return np.array(result, dtype=np.int64)


    @numba.njit
    def _pack_batch(heap: np.ndarray, start_idx: int, lengths: np.ndarray,
                    rank: int, capacity: int, n_bins: int):
        """动态批次分配: 二分查找 + LPT。

        Returns:
            (is_full, batch_size, batch_indices, total_tokens)
        """
        # 线性扫描，直到累计长度 >= capacity * n_bins
        total_len = 0
        end_idx = start_idx
        while end_idx < lengths.size:
            total_len += lengths[end_idx]
            end_idx += 1
            if total_len >= capacity * n_bins:
                break

        candidates = lengths[start_idx:end_idx]

        # 二分查找最大可装载数量
        lo, hi = 1, 1 + candidates.size
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _lpt_check(heap, candidates[:mid], capacity, n_bins):
                lo = mid
            else:
                hi = mid

        # 使用 lo 个序列分配
        batch = start_idx + _lpt_assign(heap, candidates[:lo], n_bins, rank)
        total_tokens = np.sum(candidates[:lo])

        return lo >= n_bins, lo, batch, total_tokens


# ══════════════════════════════════════════════════════════════
#  Python 回退 (numba 不可用时)
# ══════════════════════════════════════════════════════════════

def _py_pack_batch(lengths: np.ndarray, start_idx: int, capacity: int,
                   n_bins: int, rank: int):
    """Python 版批次分配回退 (更慢但无需 numba)"""
    end_idx = min(start_idx + n_bins * 4, lengths.size)
    if end_idx <= start_idx:
        return False, 0, np.array([], dtype=np.int64), 0

    candidates = lengths[start_idx:end_idx]
    batch_indices = np.arange(start_idx, end_idx, dtype=np.int64)

    # 简单轮询分配
    my_indices = batch_indices[rank::n_bins]
    total_tokens = int(np.sum(lengths[my_indices]))

    return len(my_indices) > 0, end_idx - start_idx, my_indices, total_tokens


# ══════════════════════════════════════════════════════════════
#  MultipackDistributedBatchSampler
# ══════════════════════════════════════════════════════════════

class MultipackDistributedBatchSampler(BaseModule):
    """分布式 Multipack V2 批采样器。

    在分布式训练中，每个 GPU 获得 LPT 平衡的子批次，
    最大化 token 利用率，最小化 padding。

    用法:
      sampler = MultipackDistributedBatchSampler(
          lengths=sequence_lengths,
          batch_max_length=4096,
          rank=dist.get_rank(),
          num_replicas=dist.get_world_size(),
      )
      for batch_indices in sampler.iter():
          batch = load_batch(batch_indices)
          train(batch)
    """

    def __init__(self, lengths: np.ndarray, batch_max_length: int,
                 num_replicas: Optional[int] = None, rank: Optional[int] = None,
                 drop_last_batch: bool = False, shuffle: bool = True):
        self.batch_max_length = batch_max_length
        self.drop_last_batch = drop_last_batch
        self.shuffle = shuffle

        # 自动检测分布式环境
        if num_replicas is None or rank is None:
            try:
                import torch.distributed as dist
                if dist.is_available() and dist.is_initialized():
                    num_replicas = dist.get_world_size()
                    rank = dist.get_rank()
                else:
                    num_replicas = 1
                    rank = 0
            except Exception:
                num_replicas = 1
                rank = 0

        self.num_replicas = num_replicas
        self.rank = rank
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self._use_numba = _HAS_NUMBA

        # 统计
        self.total_tokens_used = 0
        self.total_slots = 0

    def _shuffle_indices(self) -> np.ndarray:
        """打乱序列顺序（每 epoch 一次）"""
        indices = np.arange(len(self.lengths))
        if self.shuffle:
            np.random.shuffle(indices)
        self.lengths = self.lengths[indices]
        return indices

    def iter(self):
        """迭代器：每次 yield 一个批次的索引数组"""
        if self._use_numba:
            yield from self._iter_numba()
        else:
            yield from self._iter_python()

    def _iter_numba(self):
        """numba 加速的迭代器"""
        heap = np.empty(self.num_replicas + 1, dtype=self.lengths.dtype)
        start_idx = 0

        while start_idx < self.lengths.size:
            is_full, batch_size, indices, tokens = _pack_batch(
                heap, start_idx, self.lengths,
                rank=self.rank, capacity=self.batch_max_length,
                n_bins=self.num_replicas
            )
            start_idx += batch_size

            if not is_full:
                break
            if self.drop_last_batch and start_idx >= self.lengths.size:
                break

            self.total_tokens_used += tokens
            self.total_slots += self.num_replicas * self.batch_max_length

            if len(indices) > 0:
                yield indices

    def _iter_python(self):
        """Python 回退迭代器"""
        start_idx = 0
        while start_idx < self.lengths.size:
            is_full, batch_size, indices, tokens = _py_pack_batch(
                self.lengths, start_idx,
                capacity=self.batch_max_length,
                n_bins=self.num_replicas, rank=self.rank
            )
            start_idx += batch_size

            if not is_full:
                break
            if self.drop_last_batch and start_idx >= self.lengths.size:
                break

            self.total_tokens_used += tokens
            self.total_slots += self.num_replicas * self.batch_max_length

            if len(indices) > 0:
                yield indices

    def efficiency(self) -> float:
        """返回 token 利用率"""
        if self.total_slots == 0:
            return 0.0
        return self.total_tokens_used / self.total_slots

    def estimate_num_batches(self) -> int:
        """估算批次数"""
        total = np.sum(self.lengths)
        return int(np.ceil(total / (self.num_replicas * self.batch_max_length)))

    def __len__(self) -> int:
        return self.estimate_num_batches()


__all__ = [
    "MultipackDistributedBatchSampler",
]
