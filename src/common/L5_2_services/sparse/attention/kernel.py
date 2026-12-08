# -*- coding: utf-8 -*-
"""
稀疏注意力核 — 薄壳

正本: common/L4_0_engines/cognitive/attention/sparse_attention.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 97.9% 重复 L4 版本，改为重导出
"""
from __future__ import annotations

from common.L4_0_engines.cognitive.attention.sparse_attention import (
    QuantPipeline,
    DeployTierRouter,
    SparseAttentionConfig,
    SparseAttentionMask,
    HybridAttentionMix,
    QuantMethod,
    QuantConfig,
    DeployTier,
    DeployConfig,
)

__all__ = [
    "QuantPipeline",
    "DeployTierRouter",
    "SparseAttentionConfig",
    "SparseAttentionMask",
    "HybridAttentionMix",
    "QuantMethod",
    "QuantConfig",
    "DeployTier",
    "DeployConfig",
]
