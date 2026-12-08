# -*- coding: utf-8 -*-
"""TurboQuant 认知量化引擎 - 类型定义"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class PolarCompressed:
    """PolarQuant 压缩结果"""
    indices: np.ndarray           # (d,) or (batch, d) 整数索引
    norms: np.ndarray             # scalar or (batch,) L2 norm
    bit_width: int = 0

    def memory_bits(self, d: int) -> int:
        """存储开销 (bits)"""
        return d * self.bit_width + 32  # 32=norm float32


@dataclass
class QJLCompressed:
    """QJL 1-bit 随机投影压缩结果"""
    signs: np.ndarray          # (d,) or (batch, d) {+1, -1} int8
    norm: np.ndarray           # scalar or (batch,) ||r||_2


@dataclass
class TurboCompressed:
    """TurboQuant 两阶段压缩结果"""
    polar: PolarCompressed
    qjl: QJLCompressed
    bit_width: int = 0

    def total_bits(self, d: int) -> int:
        """总存储 (bits)"""
        return d * self.bit_width + 32 + 32  # (b-1)PQ + 1 QJL + 2 norms


@dataclass
class CognitiveCacheSnapshot:
    """认知状态缓存快照 — 类似 CompressedKVCache"""
    k_compressed: List[Dict] = field(default_factory=list)
    v_indices: List[np.ndarray] = field(default_factory=list)
    v_norms: List[np.ndarray] = field(default_factory=list)
    num_modules: int = 0
    seq_len: int = 0
    state_dim: int = 0


__all__ = [
    "PolarCompressed",
    "QJLCompressed",
    "TurboCompressed",
    "CognitiveCacheSnapshot",
]
