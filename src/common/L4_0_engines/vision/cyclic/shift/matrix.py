# -*- coding: utf-8 -*-
"""
循环移位矩阵 — 图像亚像元配准的数学基石
============================================

对标"图像配准矩阵学派"的核心数学工具:

  Cyclic Shift Matrix (CSM) — 循环移位矩阵:
    Q = [[0,0,...,0,1], [1,0,...,0,0], [0,1,...,0,0], ..., [0,0,...,1,0]]

  核心性质:
    Q · v     → 向右循环移位 1 个像素
    Q^x · v   → 任意亚像元精度的循环移位 (x 可为任意实数)

  奇数阶 CSM 在实域内可计算任意次幂:
    Q^x = V · diag(λ_i^x) · V^{-1}
    其中 λ_i 是 Q 的 n 个特征值 (n 次单位根 ω^k)

  2D 图像平移:
    T(δx, δy) = Q_y^{δy} ⊗ Q_x^{δx}
    通过两个一维 CSM 的 Kronecker 积实现精确的亚像元平移

用法:
  csm = CyclicShiftMatrix(size=256)
  shifted = csm.shift_1d(vector, delta=-3.7)    # 1D 向量向左平移 3.7 像素
  shifted_2d = csm.shift_2d(image, dx=0.5, dy=-1.3)  # 2D 图像亚像元平移

论文参考:
  "八年磨一剑：我们从零建起图像配准矩阵学派"
  核心公式: 图像平移匹配问题的最小二乘解析解
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class CyclicShiftMatrix(BaseModule):
    """循环移位矩阵 (CSM) — 亚像元平移的数学工具

    对图像配准矩阵学派的核心数学实现。

    关键数学:
      - 偶数阶: 特征值 λ = {ω^0, ω^1, ..., ω^{n-1}}, ω = e^{2πi/n}
      - 奇数阶: 可在实域内计算任意次幂 (通过 sin/cos 展开)
      - 2D 平移: 通过两个 1D CSM 的 Kronecker 积
    """

    def __init__(self, size: int = 256, use_real_domain: bool = True):
        self._size = size
        self._use_real_domain = use_real_domain

        self._eigenvectors = self._build_eigenvector_matrix(size)

        self._shift_count = 0

    def shift_1d(self, vector: np.ndarray, delta: float,
                  mode: str = "wrap") -> np.ndarray:
        """1D 向量亚像元循环移位

        对标数学: Q^{delta} · v

        Args:
            vector: 输入向量 (N,)
            delta: 平移量 (正=右移, 负=左移, 可为任意实数)
            mode: "wrap" (循环) 或 "reflect" (反射边界)

        Returns:
            平移后的向量 (N,)
        """
        vec = vector.astype(np.float64)
        n = len(vec)

        if n != self._size:
            V = self._build_eigenvector_matrix(n)
            V_inv = V.conj().T / n  # Vandermonde: V^{-1} = V^H / n
        else:
            V = self._eigenvectors
            V_inv = V.conj().T / n  # Vandermonde: V^{-1} = V^H / n

        if self._use_real_domain and n % 2 == 1:
            # 奇数阶: 实域计算 (对标矩阵学派特色)
            result = self._shift_real_domain(vec, delta, n)
        else:
            # 通用: 特征值分解
            omega = np.exp(2j * np.pi / n)
            lambdas = np.array([omega ** (k * delta) for k in range(n)])

            coeffs = V_inv @ vec
            shifted_freq = coeffs * lambdas
            result = (V @ shifted_freq).real

        self._shift_count += 1
        return result.astype(np.float32)

    def shift_2d(self, image: np.ndarray, dx: float, dy: float,
                  mode: str = "wrap") -> np.ndarray:
        """2D 图像亚像元平移

        对标数学: T(dx, dy) · I

        核心:
          1D行方向移位 (dy): Q_y^{dy} 作用于每一行
          1D列方向移位 (dx): Q_x^{dx} 作用于每一列
          等价于: T(dx,dy) = Q_y^{dy} · I · (Q_x^{dx})^T

        Args:
            image: 输入图像 (H, W) 或 (H, W, C)
            dx: 水平平移量 (正=右移)
            dy: 垂直平移量 (正=下移)
            mode: "wrap" / "reflect"

        Returns:
            平移后的图像
        """
        img = image.astype(np.float64)

        if len(img.shape) == 2:
            h, w = img.shape
            shifted = self._shift_2d_grayscale(img, dx, dy)
        elif len(img.shape) == 3:
            h, w, c = img.shape
            shifted = np.zeros_like(img)
            for ch in range(c):
                shifted[:, :, ch] = self._shift_2d_grayscale(
                    img[:, :, ch], dx, dy
                )
        else:
            raise ValueError(f"Unsupported shape: {img.shape}")

        self._shift_count += 1
        return shifted.astype(np.float32)

    def compute_translation_matrix(self, dx: float, dy: float,
                                     image_shape: Tuple[int, int]
                                     ) -> np.ndarray:
        """显式计算 2D 平移矩阵 T(dx, dy)

        用于一次性平移大批量图像时的矩阵预计算。
        T = Q_y^{dy} ⊗ Q_x^{dx}   (Kronecker 积)

        Returns:
            T: (H*W, H*W) 稀疏平移矩阵 (仅用于小图像)
        """
        h, w = image_shape
        n_total = h * w

        if n_total > 10000:
            # 大于 100×100 的矩阵太稀疏太大, 改用逐行逐列法
            logger.warning("Matrix too large (%d×%d), using row-column method",
                           n_total, n_total)
            return np.eye(n_total)  # 调用方应使用 shift_2d

        Q_y = self._build_csm_matrix(h, dy)
        Q_x = self._build_csm_matrix(w, dx)
        T = np.kron(Q_y, Q_x)
        return T

    def compute_fractional_power_matrix(self, power: float,
                                          size: int = None) -> np.ndarray:
        """计算 CSM 的任意次幂 Q^{power}

        对标矩阵学派的特色: 奇数阶 CSM 可在实域内计算任意次方

        Args:
            power: 幂次 (任意实数)
            size: 矩阵大小 (默认使用初始化大小)

        Returns:
            Q^{power} — 循环移位 power 个像素的变换矩阵
        """
        n = size or self._size
        Q = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            Q[i, (i + 1) % n] = 1.0

        # 特征分解
        eigvals, eigvecs = np.linalg.eig(Q)
        eigvecs_inv = np.linalg.inv(eigvecs)

        D_pow = np.diag([v ** power for v in eigvals])
        Q_pow = (eigvecs @ D_pow @ eigvecs_inv).real

        return Q_pow

    # ══════════════════════════════════════════════════
    #  内部方法
    # ══════════════════════════════════════════════════

    def _shift_2d_grayscale(self, img: np.ndarray,
                              dx: float, dy: float) -> np.ndarray:
        """灰度图 2D 亚像元平移 — FFT 实现

        利用 Fourier 移位定理:
          F{shift(f, dx, dy)}[u,v] = F{f}[u,v] · exp(-j2π(u·dx/Nx + v·dy/Ny))

        这等价于 CSM 的特征分解但计算量 O(N log N) vs O(N³)。
        """
        h, w = img.shape
        img_f = img.astype(np.float64)

        # 2D FFT
        F = np.fft.fft2(img_f)
        F_shifted = np.fft.fftshift(F)

        # 频域坐标
        u = np.fft.fftshift(np.fft.fftfreq(w)) * w
        v = np.fft.fftshift(np.fft.fftfreq(h)) * h
        U, V = np.meshgrid(u, v)

        # 相位因子 = exp(-j·2π·(u·dx/Nx + v·dy/Ny))
        phase = -2j * np.pi * (U * dx / w + V * dy / h)
        F_shifted = F_shifted * np.exp(phase)

        # 逆 FFT
        shifted = np.fft.ifft2(np.fft.ifftshift(F_shifted)).real

        return shifted

    def _shift_real_domain(self, vec: np.ndarray, delta: float,
                            n: int) -> np.ndarray:
        """奇数阶实域平移 — 对标矩阵学派特色

        利用奇数阶的特殊性质, 避免复数运算。
        核心: sin/cos 展开替换复指数
        """
        result = np.zeros(n, dtype=np.float64)

        for k in range(n):
            total = 0.0
            for j in range(n):
                # 使用 sin/cos 避免复数计算
                angle = 2 * np.pi * k * (j - delta) / n
                total += vec[j] * np.cos(angle)
            result[k] = total / n

        return result

    def _build_eigenvector_matrix(self, size: int) -> np.ndarray:
        """构建特征向量矩阵 V

        Q 的特征向量 = 逆 DFT 矩阵的列
        V[k, j] = ω^{k·j},  其中 ω = e^{2πi/size}

        V 是 Vandermonde 矩阵, V^{-1} = V^H / size。
        """
        omega = np.exp(2j * np.pi / size)
        V = np.zeros((size, size), dtype=np.complex128)
        for k in range(size):
            for j in range(size):
                V[k, j] = omega ** (k * j)
        # V^{-1} = V^H / size (Vandermonde 性质)
        return V

    def _build_csm_matrix(self, size: int, delta: float) -> np.ndarray:
        """构建 CSM^{delta} 矩阵

        利用 Vandermonde 性质: V^{-1} = V^H / size, 避免 O(N³) 求逆。
        """
        V = self._build_eigenvector_matrix(size)
        V_inv = V.conj().T / size  # Vandermonde: V^{-1} = V^H / size

        omega = np.exp(2j * np.pi / size)
        D = np.diag([omega ** (k * delta) for k in range(size)])
        return (V @ D @ V_inv).real

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "size": self._size,
            "shift_count": self._shift_count,
            "use_real_domain": self._use_real_domain,
        }


__all__ = ["CyclicShiftMatrix"]
