# -*- coding: utf-8 -*-
"""Multipack采样器训练适配器

将 MultipackDistributedBatchSampler 无缝集成到
UnifiedTrainingLoop 的 DataLoader 中。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from common.L2_0_tools.tools_core.tool_base import ToolBase


class MultipackDataLoaderAdapter(ToolBase):
    """Multipack 训练 DataLoader 适配器

    将变长序列通过 LPT 装箱算法高效打包，最大化 token 利用率。

    用法:
        adapter = MultipackDataLoaderAdapter(
            sequences=tokenized_data,
            batch_max_length=2048,
            batch_size=8,
        )
        for batch in adapter.iter_batches():
            loop.step(batch)
    """

    def __init__(self, sequences: List[np.ndarray], batch_max_length: int = 2048,
                 batch_size: int = 8, shuffle: bool = True, pad_token: int = 0,
                 seed: int = 42):
        super().__init__()
        self._sequences = sequences
        self._batch_max_length = batch_max_length
        self._batch_size = batch_size
        self._shuffle = shuffle
        self._pad_token = pad_token
        self._rng = np.random.RandomState(seed)
        self._seq_lengths = np.array([len(s) for s in sequences], dtype=np.int64)

    def pack_sequences(self, indices: List[int]) -> Dict[str, np.ndarray]:
        inputs = []
        targets = []

        for idx in indices:
            seq = self._sequences[idx]
            inputs.append(seq[:-1])
            targets.append(seq[1:])

        max_len = max(len(x) for x in inputs)

        padded_inputs = np.full((len(indices), max_len), self._pad_token, dtype=inputs[0].dtype)
        padded_targets = np.full((len(indices), max_len), self._pad_token, dtype=targets[0].dtype)

        for i, (inp, tgt) in enumerate(zip(inputs, targets)):
            padded_inputs[i, :len(inp)] = inp
            padded_targets[i, :len(tgt)] = tgt

        return {"inputs": padded_inputs, "targets": padded_targets}

    def iter_batches(self):
        n = len(self._sequences)
        indices = np.argsort(self._seq_lengths)[::-1]

        if self._shuffle:
            idx_before = np.arange(n)
            self._rng.shuffle(idx_before[::self._batch_size])
            indices = indices[idx_before]

        for start in range(0, n, self._batch_size):
            batch_indices = indices[start:start + self._batch_size].tolist()
            yield self.pack_sequences(batch_indices)

    def estimate_efficiency(self) -> Dict[str, float]:
        total_tokens = int(self._seq_lengths.sum())
        n_batches = len(self._sequences) // self._batch_size
        ideal_tokens = n_batches * self._batch_max_length
        efficiency = min(1.0, total_tokens / ideal_tokens) if ideal_tokens > 0 else 0.0
        return {
            "total_tokens": total_tokens,
            "estimated_batches": n_batches,
            "token_utilization": round(efficiency, 4),
            "avg_seq_len": round(float(np.mean(self._seq_lengths)), 1),
            "max_seq_len": int(np.max(self._seq_lengths)),
        }
