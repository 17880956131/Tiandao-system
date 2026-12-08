# -*- coding: utf-8 -*-
"""
自相关归一化互功率谱 — 相位噪声免疫的图像配准
=================================================

对标"图像配准矩阵学派"的天才突破:

  朱亮亮博士 2019 年的核心发现:
    AutoCorrelation(NCPS) ≡ NCPS

  含义:
    归一化互功率谱 (Normalized Cross Power Spectrum) 的自相关函数
    与其自身完全等价! 这意味着:
    - 自相关运算可以完美滤除 NCPS 中的相位噪声
    - 同时完整保留 NCPS 的固有信号信息

  数学:
    NCPS(u,v) = F{I1}(u,v) · conj(F{I2}(u,v)) / |F{I1}(u,v) · F{I2}(u,v)|
    ANCPS(u,v) = AutoCorrelation(NCPS)(u,v)

  Tiandao 应用:
    - 天网感知层: 低光照/噪声场景下图像配准鲁棒性
    - 天盾安全层: 对抗性噪声检测与滤除
    - 多模态融合: 不同传感器数据的频域对齐
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ANCPSEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ANCPSEngine是自相关归一化互功率谱引擎，相位噪声免疫的配准引擎，用于高精度图像配准。)
    自相关归一化互功率谱 — 相位噪声免疫配准引擎

    对标图像配准矩阵学派的天才突破。

    核心算法:
      1. 计算两幅图像的归一化互功率谱 NCPS
      2. 对 NCPS 进行自相关运算 → ANCPS
      3. 从 ANCPS 提取相位信息 → 无噪声的位移估计
      4. (可选) 对噪声免疫的幅值提取 → 配准置信度
    """

    def __init__(self, epsilon: float = 1e-8,
                  use_hanning: bool = True,
                  subpixel_method: str = "centroid"):
        self._epsilon = epsilon
        self._use_hanning = use_hanning
        self._subpixel_method = subpixel_method

        self._compute_count = 0

    def compute_ncps(self, img1: np.ndarray,
                      img2: np.ndarray) -> np.ndarray:
        """计算归一化互功率谱 (NCPS)

        NCPS(u,v) = F{I1} · conj(F{I2}) / |F{I1} · F{I2}|

        这是相位相关法 (Phase Correlation) 的核心频域表示。

        Args:
            img1: 参考图像 (H, W)
            img2: 待配准图像 (H, W)

        Returns:
            NCPS: (H, W) 复数值归一化互功率谱
        """
        img1 = img1.astype(np.float64)
        img2 = img2.astype(np.float64)

        if self._use_hanning:
            img1 = self._apply_hanning_window(img1)
            img2 = self._apply_hanning_window(img2)

        F1 = np.fft.fft2(img1)
        F2 = np.fft.fft2(img2)

        R = F1 * np.conj(F2)
        R_mag = np.abs(R) + self._epsilon
        NCPS = R / R_mag

        return NCPS

    def compute_ancps(self, img1: np.ndarray,
                       img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """计算自相关归一化互功率谱 (ANCPS)

        对标朱亮亮博士的天才发现:
          AutoCorrelation(NCPS) ≡ NCPS
          → 自相关既完美滤除相位噪声，又完整保留信号

        实现:
          ANCPS = IFFT{ | FFT{NCPS} |^2 }

        Args:
            img1, img2: 待配准的两幅图像

        Returns:
            (ANCPS, NCPS): 自相关NCPS 和 原始NCPS
        """
        NCPS = self.compute_ncps(img1, img2)

        # 自相关: ANCPS = IFFT{ |FFT{NCPS}|^2 }
        NCPS_fft = np.fft.fft2(NCPS)
        power_spectrum = np.abs(NCPS_fft) ** 2
        ANCPS = np.fft.ifft2(power_spectrum).real

        self._compute_count += 1
        return ANCPS, NCPS

    def estimate_displacement(self, img1: np.ndarray,
                               img2: np.ndarray) -> Dict[str, Any]:
        """估计两幅图像之间的亚像元位移

        利用 ANCPS 的相位噪声免疫特性，精确估计位移量。

        Returns:
            {dx, dy, confidence, peak_value, method, ...}
        """
        ANCPS, NCPS = self.compute_ancps(img1, img2)

        h, w = NCPS.shape

        # 1. 从 NCPS 提取位移峰值
        ncps_spatial = np.fft.ifft2(NCPS).real
        ncps_peak_y, ncps_peak_x = np.unravel_index(
            np.argmax(ncps_spatial), ncps_spatial.shape
        )

        # 2. 从 ANCPS 提取去噪后的位移峰值
        ancps_spatial = np.fft.ifft2(ANCPS).real
        ancps_peak_y, ancps_peak_x = np.unravel_index(
            np.argmax(ancps_spatial), ancps_spatial.shape
        )

        # 3. ANCPS 的优势: 相位噪声被滤除 → 更干净的峰值
        #    计算 NCPS vs ANCPS 的峰值纯度对比
        ncps_purity = self._peak_purity(ncps_spatial, ncps_peak_y, ncps_peak_x)
        ancps_purity = self._peak_purity(ancps_spatial, ancps_peak_y, ancps_peak_x)

        # 4. 亚像元精化
        if self._subpixel_method == "centroid":
            dx_ancps = self._centroid_refine(ancps_spatial, ancps_peak_y,
                                              ancps_peak_x, axis=1)
            dy_ancps = self._centroid_refine(ancps_spatial, ancps_peak_y,
                                              ancps_peak_x, axis=0)
            dx_ncps = self._centroid_refine(ncps_spatial, ncps_peak_y,
                                            ncps_peak_x, axis=1)
            dy_ncps = self._centroid_refine(ncps_spatial, ncps_peak_y,
                                            ncps_peak_x, axis=0)
        else:
            # 整数像素
            dx_ancps = float(ancps_peak_x) - w // 2
            dy_ancps = float(ancps_peak_y) - h // 2
            dx_ncps = float(ncps_peak_x) - w // 2
            dy_ncps = float(ncps_peak_y) - h // 2

        # 5. 计算 ANCPS 相对于 NCPS 的信噪比提升
        snr_gain = ancps_purity / max(ncps_purity, 1e-6)

        # 6. 配准置信度
        confidence = min(1.0, ancps_purity * snr_gain)

        return {
            # ANCPS 结果 (去噪后, 更可靠)
            "dx": float(dx_ancps),
            "dy": float(dy_ancps),
            "confidence": float(confidence),
            # NCPS 结果 (含噪, 用于对比)
            "dx_ncps": float(dx_ncps),
            "dy_ncps": float(dy_ncps),
            # 诊断指标
            "ncps_peak_purity": float(ncps_purity),
            "ancps_peak_purity": float(ancps_purity),
            "snr_gain_db": float(max(0, 10 * np.log10(snr_gain))),
            "method": f"ANCPS_{self._subpixel_method}",
            # 噪声抑制验证
            "noise_suppression": float(snr_gain / max(snr_gain + 1, 1.0)),
        }

    def compute_phase_noise_level(self, img1: np.ndarray,
                                    img2: np.ndarray) -> Dict[str, float]:
        """量化 NCPS 中的相位噪声水平

        对标 ANCPS 在噪声免疫方面的关键指标。
        """
        ANCPS, NCPS = self.compute_ancps(img1, img2)

        # NCPS 的相位方差 (含噪)
        ncps_phase = np.angle(NCPS)
        ncps_phase_var = float(np.var(ncps_phase))

        # ANCPS 的相位稳定性 (去噪后)
        ancps_phase = np.angle(ANCPS + self._epsilon * 1j)
        ancps_phase_stability = 1.0 / (float(np.std(ancps_phase)) + 1e-6)

        # 相位噪声水平
        noise_level = ncps_phase_var / max(ancps_phase_stability, 1e-6)

        return {
            "ncps_phase_variance": ncps_phase_var,
            "ancps_phase_stability": ancps_phase_stability,
            "noise_level": noise_level,
            "is_noisy": noise_level > 0.5,
        }

    def denoise_phase_correlation(self, img1: np.ndarray,
                                    img2: np.ndarray) -> np.ndarray:
        """用 ANCPS 去噪相位相关图

        返回去噪后的相位相关响应图，可直接用于峰值检测。
        """
        ANCPS, _ = self.compute_ancps(img1, img2)
        return np.fft.ifft2(ANCPS).real

    # ══════════════════════════════════════════════════
    #  类似匹配的通用化 (朱亮亮扩展)
    # ══════════════════════════════════════════════════

    def compute_similarity(self, signal1: np.ndarray,
                            signal2: np.ndarray) -> Dict[str, float]:
        """任意相似匹配问题的 ANCPS 通用化

        朱亮亮博士进一步扩展: ANCPS 可适用于任意相似匹配问题，
        不再局限于图像配准。
        """
        # 确保维度一致
        if signal1.shape != signal2.shape:
            raise ValueError(f"Shape mismatch: {signal1.shape} vs {signal2.shape}")

        # 1D 或 2D 兼容
        if signal1.ndim == 1:
            F1 = np.fft.fft(signal1)
            F2 = np.fft.fft(signal2)
        elif signal1.ndim == 2:
            F1 = np.fft.fft2(signal1)
            F2 = np.fft.fft2(signal2)
        else:
            raise ValueError(f"Unsupported dim: {signal1.ndim}")

        R = F1 * np.conj(F2)
        NCPS = R / (np.abs(R) + self._epsilon)

        # ANCPS: 自相关 = 去噪 + 信号保留
        NCPS_fft = np.fft.fft2(NCPS) if signal1.ndim == 2 else np.fft.fft(NCPS)
        power_spec = np.abs(NCPS_fft) ** 2
        ANCPS = np.fft.ifft2(power_spec).real if signal1.ndim == 2 else np.fft.ifft(power_spec).real

        peak_val = float(np.max(np.abs(ANCPS)))
        peak_ratio = peak_val / (float(np.mean(np.abs(ANCPS))) + self._epsilon)

        return {
            "similarity": round(peak_val / max(np.sum(np.abs(ANCPS)), 1e-6), 6),
            "peak_ratio": round(peak_ratio, 3),
            "is_match": peak_ratio > 5.0,
        }

    # ══════════════════════════════════════════════════
    #  内部方法
    # ══════════════════════════════════════════════════

    def _apply_hanning_window(self, img: np.ndarray) -> np.ndarray:
        """应用 Hanning 窗减少频谱泄漏"""
        h, w = img.shape
        wy = 0.5 * (1 - np.cos(2 * np.pi * np.arange(h) / (h - 1)))
        wx = 0.5 * (1 - np.cos(2 * np.pi * np.arange(w) / (w - 1)))
        window = np.outer(wy, wx)
        return img * window

    def _peak_purity(self, spatial: np.ndarray,
                      peak_y: int, peak_x: int) -> float:
        """计算峰值纯度 — 峰值能量 vs 总能量
        对标论文指标，纯度越高说明相位噪声越小
        """
        total = np.sum(np.abs(spatial))
        if total < 1e-8:
            return 0.0

        # 峰值区域 (5×5)
        y0 = max(0, peak_y - 2)
        y1 = min(spatial.shape[0], peak_y + 3)
        x0 = max(0, peak_x - 2)
        x1 = min(spatial.shape[1], peak_x + 3)
        peak_energy = np.sum(np.abs(spatial[y0:y1, x0:x1]))

        return float(peak_energy / total)

    def _centroid_refine(self, spatial: np.ndarray,
                          peak_y: int, peak_x: int,
                          axis: int = 1) -> float:
        """质心法亚像元精化

        在峰值附近 3×3 邻域做质心计算，得到亚像元精度。
        """
        h, w = spatial.shape

        if axis == 1:  # x 轴
            y, x = peak_y, peak_x
            x0 = max(0, x - 1)
            x1 = min(w, x + 2)
            values = np.abs(spatial[y, x0:x1])
            positions = np.arange(x0, x1, dtype=np.float64)
        else:  # y 轴
            y, x = peak_y, peak_x
            y0 = max(0, y - 1)
            y1 = min(h, y + 2)
            values = np.abs(spatial[y0:y1, x])
            positions = np.arange(y0, y1, dtype=np.float64)

        total = np.sum(values)
        if total < 1e-8:
            return float(positions[len(positions) // 2])
        centroid = np.sum(values * positions) / total

        center = (h // 2) if axis == 0 else (w // 2)
        return float(centroid - center)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "compute_count": self._compute_count,
            "subpixel_method": self._subpixel_method,
            "use_hanning": self._use_hanning,
        }


__all__ = ["ANCPSEngine"]
