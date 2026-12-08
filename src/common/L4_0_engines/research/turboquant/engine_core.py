# -*- coding: utf-8 -*-
"""TurboQuant 认知量化引擎 - 核心量化逻辑"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L3_0_base.quant.core import (
    BaseQuantizer,
    PolarStateQuantizer as BasePolarStateQuantizer,
    QJLSignCompressor as BaseQJLSignCompressor,
    TurboStateQuantizer as BaseTurboStateQuantizer,
)
import math
import numpy as np
from collections import deque
from typing import Any, Dict, Tuple

from common.L1_0_definitions.types.turboquant.engine_types import (
    PolarCompressed,
    QJLCompressed,
    TurboCompressed,
)
import logging
_logger = logging.getLogger(__name__)

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError as e:
    _logger.debug("engine_core 执行失败: %s", e)
    HAS_SCIPY = False


# ═══════════════════════════════════════════════════════
# 1. Codebook — 最优码本构造
# ═══════════════════════════════════════════════════════
class CodebookBuilder(BaseModule):
    """TurboQuant optimal_centroids — 最优标量量化码本

    TurboQuant 核心:
      - 随机旋转后, 每坐标服从 Beta(d/2, d/2) ≈ N(0, 1/d)
      - 1-bit: 闭合解 c = √(2/(πd))
      - 2-bit: 闭合解 [-1.51, -0.453, 0.453, 1.51]/√d
      - 3+bit: Lloyd-Max 迭代 (边界↔质心交替)

    Tiandao 适配:
      认知状态向量量化 — 旋转后每维独立的均值分离
    """

    QJL_CONST = np.sqrt(math.pi / 2)  # QJL 反量化常数

    @staticmethod
    def build(bit_width: int, d: int) -> np.ndarray:
        """构建 optimal centroids"""
        n = 1 << bit_width

        if bit_width == 1:
            c = math.sqrt(2.0 / (math.pi * d))
            return np.array([-c, c], dtype=np.float32)

        if bit_width == 2:
            return np.array([-1.51, -0.453, 0.453, 1.51], dtype=np.float32) / math.sqrt(d)

        return CodebookBuilder._lloyds(n, sigma=1.0 / math.sqrt(d))

    @staticmethod
    def _lloyds(n: int, sigma: float, n_iter: int = 50) -> np.ndarray:
        """Lloyd-Max 迭代: 边界↔质心交替"""
        if HAS_SCIPY:
            boundaries = stats.norm.ppf(
                np.linspace(0, 1, n + 1)[1:-1], scale=sigma
            )
            centroids = np.zeros(n, dtype=np.float32)

            for _ in range(n_iter):
                centroids[0] = CodebookBuilder._cond_exp(sigma, -np.inf, boundaries[0])
                for i in range(1, n - 1):
                    centroids[i] = CodebookBuilder._cond_exp(
                        sigma, boundaries[i - 1], boundaries[i]
                    )
                centroids[-1] = CodebookBuilder._cond_exp(
                    sigma, boundaries[-1], np.inf
                )
                boundaries = (centroids[:-1] + centroids[1:]) / 2.0

            return centroids
        else:
            quantiles = np.linspace(0, 1, n + 1)[1:-1]
            bounds = sigma * math.sqrt(2) * np.array(
                [CodebookBuilder._approx_erfinv(2 * q - 1) for q in quantiles]
            )
            return np.array(
                [-(sigma * 1.5)] + list(bounds) + [sigma * 1.5],
                dtype=np.float32
            )

    @staticmethod
    def _cond_exp(sigma: float, a: float, b: float) -> float:
        """E[X | a<X<b] for X~N(0,σ²)"""
        if HAS_SCIPY:
            a_std = a / sigma if np.isfinite(a) else a
            b_std = b / sigma if np.isfinite(b) else b
            phi_a = stats.norm.pdf(a_std)
            phi_b = stats.norm.pdf(b_std)
            Phi_a = stats.norm.cdf(a_std) if np.isfinite(a) else 0.0
            Phi_b = stats.norm.cdf(b_std) if np.isfinite(b) else 1.0
            denom = max(Phi_b - Phi_a, 1e-15)
            return float(sigma * (phi_a - phi_b) / denom)
        return 0.0

    @staticmethod
    def _approx_erfinv(x: float) -> float:
        a = 0.147
        sign = 1.0 if x >= 0 else -1.0
        x = abs(x)
        t = math.log(1 - x * x)
        t2 = 2.0 / (math.pi * a) + t / 2.0
        return sign * math.sqrt(-t2 + math.sqrt(t2 * t2 - t / a))

    @staticmethod
    def nearest_indices(y: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """最近质心索引 (向量化)"""
        diff = np.abs(y[..., None] - centroids[None, :])
        return np.argmin(diff, axis=-1)

    @staticmethod
    def random_rotation(d: int, seed: int = 42) -> np.ndarray:
        """随机旋转矩阵 (Haar 分布)"""
        rng = np.random.RandomState(seed)
        A = rng.randn(d, d).astype(np.float32)
        Q, R = np.linalg.qr(A)
        sign = np.sign(np.diag(R))
        Q = Q * sign[None, :]
        return Q.astype(np.float32)


# ═══════════════════════════════════════════════════════
# 2. PolarStateQuantizer (TurboQuant PolarQuant)
# ═══════════════════════════════════════════════════════
class PolarStateQuantizer(BaseQuantizer):
    """TurboQuant PolarQuant — 随机旋转 + 最优码本量化

    TurboQuant Algorithm 1:
      1. norm = ||x||_2 提取
      2. x_normed = x / norm
      3. y = R·x_normed  (随机旋转)
      4. indices = nearest_centroid(y, codebook)  (MSE最优)

    Tiandao 适配:
      认知状态压缩 — 4D状态→1bit 存储减少75%

    2026-08-14：基类从 L3 superseded 壳改 BaseQuantizer（[占位状态治理]）
    """

    def __init__(self, d: int, bit_width: int,
                 seed: int = 42, norm_correction: bool = True):
        self._d = d
        self._bit_width = bit_width
        self._n_centroids = 1 << bit_width
        self._norm_correction = norm_correction

        self._rotation = CodebookBuilder.random_rotation(d, seed)
        self._centroids = CodebookBuilder.build(bit_width, d)

        self._compress_history: deque = deque(maxlen=100)

    def compress(self, x: np.ndarray) -> PolarCompressed:
        """TurboQuant compress — 状态→整数索引"""
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]

        norms = np.linalg.norm(x, axis=1)
        safe = np.where(norms > 0, norms, 1.0)
        x_normed = x / safe[:, np.newaxis]

        y = (self._rotation @ x_normed.T).T
        indices = CodebookBuilder.nearest_indices(y, self._centroids)

        self._compress_history.append({
            "norm_mean": float(norms.mean()),
            "accuracy": round(float(np.mean(
                np.linalg.norm(self.decompress(
                    PolarCompressed(indices, norms, self._bit_width)) - x, axis=1)
            )), 6),
        })

        if single:
            return PolarCompressed(indices[0], norms[0], self._bit_width)
        return PolarCompressed(indices, norms, self._bit_width)

    def decompress(self, pc: PolarCompressed) -> np.ndarray:
        """TurboQuant decompress — 索引→状态"""
        single = pc.indices.ndim == 1
        indices = pc.indices
        norms = pc.norms

        if single:
            indices = indices[np.newaxis, :]
            norms = np.array([norms])

        y_hat = self._centroids[indices]

        if self._norm_correction:
            y_hat_norms = np.linalg.norm(y_hat, axis=1, keepdims=True)
            y_hat_norms = np.where(y_hat_norms > 1e-10, y_hat_norms, 1.0)
            y_hat = y_hat / y_hat_norms

        x_hat = (self._rotation.T @ y_hat.T).T * norms[:, np.newaxis]

        return x_hat[0] if single else x_hat

    def compress_with_residual(self, x: np.ndarray) -> Tuple[PolarCompressed, np.ndarray]:
        """TurboQuant quantize_and_residual — 压缩+残差"""
        pc = self.compress(x)
        x_hat = self.decompress(pc)
        residual = x - x_hat
        return pc, residual

    def compression_ratio(self, original_bits: int = 16) -> float:
        return self._d * original_bits / (self._d * self._bit_width + 32)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._d, "bits": self._bit_width,
            "ratio": round(self.compression_ratio(), 1),
            "centroids": self._n_centroids,
            "method": "PolarQuant (rotation + optimal codebook)",
        }


# ═══════════════════════════════════════════════════════
# 3. QJL Sign Compressor (TurboQuant QJL)
# ═══════════════════════════════════════════════════════
class QJLSignCompressorEngineCore(BaseModule):
    """TurboQuant QJL — 1-bit 随机投影保内积

    TurboQuant QJL (Quantized Johnson-Lindenstrauss):
      z = sign(S·x)  where S_{ij} ~ N(0,1)
      x_hat = √(π/2) / d · S^T·z

    关键性质: 无偏估计 + 最优 1-bit
    """

    QJL_CONST = np.sqrt(np.pi / 2)

    def __init__(self, d: int, seed: int = 123):
        self._d = d
        rng = np.random.RandomState(seed)
        self._S = rng.randn(d, d).astype(np.float32)

    def compress(self, r: np.ndarray) -> QJLCompressed:
        """压缩残差 → sign bits"""
        single = r.ndim == 1
        if single:
            r = r[np.newaxis, :]

        norms = np.linalg.norm(r, axis=1)
        projected = (self._S @ r.T).T
        signs = np.sign(projected).astype(np.int8)
        signs[signs == 0] = 1

        if single:
            return QJLCompressed(signs[0], norms[0])
        return QJLCompressed(signs, norms)

    def decompress(self, qc: QJLCompressed) -> np.ndarray:
        """解压 sign bits"""
        single = qc.signs.ndim == 1
        signs = qc.signs
        norms_data = qc.norm

        if single:
            signs = signs[None, :].astype(np.float32)
            norms_data = np.array([norms_data])
        else:
            signs = signs.astype(np.float32)

        x_hat = (self.QJL_CONST / self._d) * (self._S.T @ signs.T).T

        safe_norms = np.where(norms_data > 0, norms_data, 1.0)
        x_hat_norms = np.linalg.norm(x_hat, axis=1, keepdims=True)
        x_hat_norms = np.where(x_hat_norms > 1e-10, x_hat_norms, 1.0)
        x_hat = x_hat * (safe_norms[:, np.newaxis] / x_hat_norms)

        return x_hat[0] if single else x_hat

    def inner_product_test(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """验证内积保持: ip_original vs ip_compressed"""
        cx = self.compress(x)
        cy = self.compress(y)
        x_hat = self.decompress(cx)
        y_hat = self.decompress(cy)

        ip_orig = float(np.dot(x, y))
        ip_comp = float(np.dot(x_hat, y_hat))

        return {
            "original": round(ip_orig, 4),
            "compressed": round(ip_comp, 4),
            "error_pct": round(abs(ip_orig - ip_comp) / max(abs(ip_orig), 1e-10) * 100, 2),
        }


# ═══════════════════════════════════════════════════════
# 4. TurboStateQuantizer (TurboQuant Algorithm 2)
# ═══════════════════════════════════════════════════════
class TurboStateQuantizerEngineCore(BaseQuantizer):
    """TurboQuant Algorithm 2 — 两阶段最优量化 (内积保持)

    TurboQuant 全流程:
      Stage1: PolarQuant(b-1 bits) → MSE最优压缩
      Stage2: QJL(1 bit) → 消除残差偏差

    总计: b bits/坐标, 近似最优内积扭曲

    2026-08-14：基类从 L3 superseded 壳改 BaseQuantizer（[占位状态治理]）
    """

    def __init__(self, d: int, bit_width: int, seed: int = 42,
                 norm_correction: bool = True):
        if bit_width < 2:
            raise ValueError(f"TurboQuant needs bit_width>=2, got {bit_width}")

        self._d = d
        self._bit_width = bit_width

        self._polar = PolarStateQuantizer(d, bit_width - 1, seed, norm_correction)
        self._qjl = QJLSignCompressorEngineCore(d, seed + 1000)

        self._compression_history: deque = deque(maxlen=50)

    def compress(self, x: np.ndarray) -> TurboCompressed:
        """两阶段压缩"""
        pc, residual = self._polar.compress_with_residual(x)
        qc = self._qjl.compress(residual)

        self._compression_history.append({
            "polar_bits": pc.bit_width,
            "qjl_bits": 1,
            "total": self._bit_width,
        })

        return TurboCompressed(polar=pc, qjl=qc, bit_width=self._bit_width)

    def decompress(self, tc: TurboCompressed) -> np.ndarray:
        x_polar = self._polar.decompress(tc.polar)
        x_qjl = self._qjl.decompress(tc.qjl)
        return x_polar + x_qjl

    def compression_ratio(self, original_bits: int = 16) -> float:
        per_original = self._d * original_bits
        per_compressed = self._d * self._bit_width + 64
        return per_original / per_compressed

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._d,
            "bits": self._bit_width,
            "ratio": round(self.compression_ratio(), 1),
            "method": "TurboQuant (PolarQuant+QJL, inner-product optimal)",
        }


__all__ = [
    "CodebookBuilder",
    "PolarStateQuantizer",
    "QJLSignCompressor",
    "TurboStateQuantizer",
]

# ── 历史别名（L37 惯例） ────────────────────────────────────────
# engine.py 按公开名导入 QJLSignCompressor/TurboStateQuantizer，
# 实现类实际为 *EngineCore 后缀（演化命名），此处保留公开名别名。
QJLSignCompressor = QJLSignCompressorEngineCore
TurboStateQuantizer = TurboStateQuantizerEngineCore
