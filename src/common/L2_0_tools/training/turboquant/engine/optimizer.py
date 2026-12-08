# -*- coding: utf-8 -*-
"""TurboQuant 认知量化引擎 - 优化器与路由"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import math
import numpy as np
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.types.turboquant.engine_types import (
    PolarCompressed,
    QJLCompressed,
    TurboCompressed,
    CognitiveCacheSnapshot,
)
from .turboquant_engine_core import (
    PolarStateQuantizer,
    QJLSignCompressor,
    TurboStateQuantizer,
)


# ═══════════════════════════════════════════════════════
# 1. AdaptiveBitAllocator (TurboQuant Outlier Strategy)
# ═══════════════════════════════════════════════════════
class AdaptiveBitAllocator(ToolBase):
    """TurboQuant Outlier Channel — 非整数比特率分配

    TurboQuant 核心:
      - 高激活通道(outlier) → 更多 bits
      - 低激活通道(normal) → 更少 bits
      - 加权: target = (n_hi*hi_bits + n_lo*lo_bits) / d

    Tiandao 适配:
      认知状态维度的重要度自适应 — 核心维度高bit, 边沿低bit
    """

    def __init__(self, d: int, target_bits: float, seed: int = 42):
        self._d = d
        self._target = target_bits

        lo = int(math.floor(target_bits))
        hi = lo + 1
        frac = target_bits - lo

        self._n_hi = int(round(d * frac))
        self._n_lo = d - self._n_hi
        self._hi_bits = hi
        self._lo_bits = lo
        self._effective = (self._n_hi * hi + self._n_lo * lo) / d

        self._hi_idx = np.arange(self._n_hi)
        self._lo_idx = np.arange(self._n_hi, d)

        self._pq_hi = PolarStateQuantizer(self._n_hi, hi - 1, seed) if self._n_hi > 0 else None
        self._pq_lo = PolarStateQuantizer(self._n_lo, lo - 1, seed + 500) if self._n_lo > 0 else None
        self._qjl = QJLSignCompressor(d, seed + 1000)

    def compress(self, x: np.ndarray) -> Dict[str, Any]:
        """分块压缩: 高bit通道 + 低bit通道"""
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]

        batch = x.shape[0]

        x_hi = x[:, self._hi_idx]
        if self._pq_hi is not None:
            pc_hi, res_hi = self._pq_hi.compress_with_residual(
                x_hi if batch > 1 else x_hi[0]
            )
        else:
            pc_hi = PolarCompressed(np.array([]), np.array([]), 0)
            res_hi = np.zeros_like(x_hi)

        x_lo = x[:, self._lo_idx]
        if self._pq_lo is not None:
            pc_lo, res_lo = self._pq_lo.compress_with_residual(
                x_lo if batch > 1 else x_lo[0]
            )
        else:
            pc_lo = PolarCompressed(np.array([]), np.array([]), 0)
            res_lo = np.zeros_like(x_lo)

        full_res = np.zeros((batch, self._d), dtype=np.float32)
        full_res[:, self._hi_idx] = res_hi if batch > 1 else res_hi[None, :] if pc_hi.indices.size > 0 else 0
        full_res[:, self._lo_idx] = res_lo if batch > 1 else res_lo[None, :] if pc_lo.indices.size > 0 else 0

        qc = self._qjl.compress(full_res[0] if single else full_res)

        return {
            "hi": {"indices": pc_hi.indices, "norms": pc_hi.norms, "bits": self._hi_bits},
            "lo": {"indices": pc_lo.indices, "norms": pc_lo.norms, "bits": self._lo_bits},
            "qjl": qc,
            "effective_bits": self._effective,
        }

    def decompress(self, compressed: dict) -> np.ndarray:
        single = compressed["qjl"].signs.ndim == 1

        x_hi = self._pq_hi.decompress(
            PolarCompressed(compressed["hi"]["indices"], compressed["hi"]["norms"])
        ) if self._pq_hi else np.zeros(0)

        x_lo = self._pq_lo.decompress(
            PolarCompressed(compressed["lo"]["indices"], compressed["lo"]["norms"])
        ) if self._pq_lo else np.zeros(0)

        x_qjl = self._qjl.decompress(compressed["qjl"])

        if single:
            result = np.zeros(self._d, dtype=np.float32)
            if self._n_hi > 0:
                result[self._hi_idx] = x_hi
            if self._n_lo > 0:
                result[self._lo_idx] = x_lo
            result += x_qjl
            return result

        batch = compressed["qjl"].signs.shape[0]
        result = np.zeros((batch, self._d), dtype=np.float32)
        if self._n_hi > 0:
            result[:, self._hi_idx] = x_hi
        if self._n_lo > 0:
            result[:, self._lo_idx] = x_lo
        result += x_qjl
        return result

    def compression_ratio(self, original_bits: int = 16) -> float:
        per_vector = self._d * self._effective + 32 + 64
        return self._d * original_bits / per_vector

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._d,
            "target_bits": self._target,
            "effective_bits": self._effective,
            "hi_channels": self._n_hi,
            "lo_channels": self._n_lo,
            "method": "Outlier Adaptive Bit Allocation",
        }


# ═══════════════════════════════════════════════════════
# 2. StateTypeRouter — KV不对称处理 + 流式压缩
# ═══════════════════════════════════════════════════════
class StateTypeRouter(ToolBase):
    """TurboQuant KVCacheCompressor — 不同状态类型用不同压缩

    TurboQuant 设计:
      - K cache: TurboQuant(b bits) — 内积保持 (attention scores)
      - V cache: PolarQuant(b bits) — MSE 保持 (value aggregation)
      - 每token独立压缩 (head_dim 维向量)

    Tiandao 适配:
      - 认知K (query-like): TurboQuant 保持内积
      - 认知V (state-like): PolarQuant 保持MSE
      - 流式: 新认知状态到达 → 单独压缩 → 追加到缓存
    """

    def __init__(self, state_dim: int = 256,
                 k_bits: int = 3, v_bits: int = 2,
                 seed: int = 42):
        self._dim = state_dim
        self._k_bits = k_bits
        self._v_bits = v_bits

        self._k_quantizer = TurboStateQuantizer(state_dim, k_bits, seed)
        self._v_quantizer = PolarStateQuantizer(state_dim, v_bits, seed + 500)

        self._cache = CognitiveCacheSnapshot(state_dim=state_dim)
        self._total_tokens = 0

    def compress_token(self, k_vec: np.ndarray,
                        v_vec: np.ndarray = None,
                        module_idx: int = 0):
        """TurboQuant compress_token — 流式压缩单个token"""
        k_comp = self._k_quantizer.compress(k_vec)

        if v_vec is not None:
            v_pc = self._v_quantizer.compress(v_vec)
        else:
            v_pc = PolarCompressed(np.zeros(0), np.array(0.0), 0)

        while len(self._cache.k_compressed) <= module_idx:
            self._cache.k_compressed.append([])
            self._cache.v_indices.append([])
            self._cache.v_norms.append([])

        self._cache.k_compressed[module_idx].append({
            "polar": k_comp.polar, "qjl": k_comp.qjl,
        })
        self._cache.v_indices[module_idx].append(v_pc.indices)
        self._cache.v_norms[module_idx].append(v_pc.norms)
        self._total_tokens += 1

    def decompress_token(self, module_idx: int,
                          token_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """解压单个token"""
        k_entry = self._cache.k_compressed[module_idx][token_idx]
        k_comp = TurboCompressed(
            polar=k_entry["polar"], qjl=k_entry["qjl"],
            bit_width=self._k_bits,
        )
        k_hat = self._k_quantizer.decompress(k_comp)

        v_idx = self._cache.v_indices[module_idx][token_idx]
        v_norm = self._cache.v_norms[module_idx][token_idx]
        if v_idx.size > 0:
            v_hat = self._v_quantizer.decompress(
                PolarCompressed(v_idx, v_norm, self._v_bits)
            )
        else:
            v_hat = np.zeros(self._dim, dtype=np.float32)

        return k_hat, v_hat

    def compression_ratio(self) -> float:
        k_ratio = self._k_quantizer.compression_ratio(16)
        v_ratio = self._v_quantizer.compression_ratio(16)
        return round((k_ratio + v_ratio) / 2, 1)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "state_dim": self._dim,
            "k_bits": self._k_bits,
            "v_bits": self._v_bits,
            "k_method": "TurboQuant (inner product)",
            "v_method": "PolarQuant (MSE)",
            "total_tokens": self._total_tokens,
            "compression_ratio": self.compression_ratio(),
        }


# ═══════════════════════════════════════════════════════
# 3. TurboQuant 模式总管
# ═══════════════════════════════════════════════════════
class TurboQuantPatternsEngine(ToolBase):
    """(P37 审计：项目共约100个Engine类。TurboQuantPatternsEngine是TurboQuant核心模式整合引擎(L2)，多种量化器集成。)

    TurboQuant 核心模式整合"""

    def __init__(self, dim: int = 128):
        self._dim = dim
        self.polar_2bit = PolarStateQuantizer(dim, bit_width=2, seed=42)
        self.qjl_compressor = QJLSignCompressor(dim, seed=123)
        self.turbo_3bit = TurboStateQuantizer(dim, bit_width=3, seed=42)
        self.adaptive_25 = AdaptiveBitAllocator(dim, target_bits=2.5, seed=42)
        self.router = StateTypeRouter(dim, k_bits=3, v_bits=2)

    def demo_all(self) -> Dict[str, Any]:
        x = np.random.randn(self._dim).astype(np.float32) * 0.5

        pc = self.polar_2bit.compress(x)
        x_hat_2 = self.polar_2bit.decompress(pc)

        tc = self.turbo_3bit.compress(x)
        x_hat_3 = self.turbo_3bit.decompress(tc)

        y = np.random.randn(self._dim).astype(np.float32) * 0.5
        ip_test = self.qjl_compressor.inner_product_test(x, y)

        ad = self.adaptive_25.compress(x)
        x_hat_25 = self.adaptive_25.decompress(ad)

        return {
            "polar_2bit_mse": round(float(np.mean((x - x_hat_2) ** 2)), 6),
            "turbo_3bit_mse": round(float(np.mean((x - x_hat_3) ** 2)), 6),
            "qjl_ip_test": ip_test,
            "adaptive_25_mse": round(float(np.mean((x - x_hat_25) ** 2)), 6),
            "compression_2bit": self.polar_2bit.compression_ratio(),
            "compression_3bit": self.turbo_3bit.compression_ratio(),
            "compression_25bit": self.adaptive_25.compression_ratio(),
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "polar_2bit": self.polar_2bit.stats,
            "turbo_3bit": self.turbo_3bit.stats,
            "adaptive": self.adaptive_25.stats,
            "router": self.router.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_tq: Optional[TurboQuantPatternsEngine] = None


def get_turboquant_engine() -> TurboQuantPatternsEngine:
    global _default_tq
    if _default_tq is None:
        _default_tq = TurboQuantPatternsEngine()
    return _default_tq


__all__ = [
    "AdaptiveBitAllocator",
    "StateTypeRouter",
    "TurboQuantPatternsEngine",
    "get_turboquant_engine",
]
