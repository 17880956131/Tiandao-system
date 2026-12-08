# -*- coding: utf-8 -*-
"""
衍射深度神经网络模拟器 — 角谱传播算法 + 多层相位调制
=======================================================

核心算法 (对标 UCLA D2NN 论文 "All-Optical Machine Learning Using Diffractive
          Deep Neural Networks", Science 2018):

  1. 角谱传播 (Angular Spectrum Propagation):
     - 输入光场经过傅里叶变换进入频域
     - 乘以传递函数 H(fx,fy) = exp(j·2π·z·sqrt(1/λ²-fx²-fy²))
     - 傅里叶逆变换回到空域
     - 这是麦克斯韦方程在自由空间中的精确解

  2. 相位调制层:
     - 每层: 经过角谱传播 → 乘以复透射率 exp(j·φ) → 继续传播
     - φ 是每层的可学习参数
     - 5~8 层即可完成 MNIST 分类

  3. 光学反向传播 (Adjoint Method):
     - 通过伴随场计算每层相位梯度
     - 等价于光学共轭波的反向传播

物理参数:
  - 波长: λ = 532nm (绿光) 或 850nm (近红外)
  - 像素尺寸: Δx = 8μm (空间光调制器典型值)
  - 层间距离: z = 30mm (Fraunhofer远场条件)
  - 层数: 5~10 (可学习相位层)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.optical.interface import (
    IOpticalAccelerator, OpticalMode, OpticalPhase,
)

logger = logging.getLogger(__name__)


class D2NNSimulator(IOpticalAccelerator):
    """衍射深度神经网络模拟器

    实现全光学计算的前向+反向传播:
      - 角谱传播 (精确的自由空间光传输)
      - 多层相位调制 (可学习光学权重)
      - 伴随法梯度计算 (光路反向传播)

    用法:
      d2nn = D2NNSimulator(num_layers=5, input_shape=(200, 200))
      d2nn.set_phases_random()
      output = d2nn.forward(input_image)
      gradients = d2nn.backward(label_mask)
    """

    def __init__(self, num_layers: int = 5,
                 input_shape: Tuple[int, int] = (200, 200),
                 output_detector_regions: int = 10,
                 wavelength_nm: float = 532.0,
                 pixel_size_um: float = 8.0,
                 layer_distance_mm: float = 30.0,
                 phase_levels: int = 256):
        super().__init__(
            name="d2nn",
            mode=OpticalMode.SIMULATION,
            wavelength_nm=wavelength_nm,
            pixel_size_um=pixel_size_um,
            num_layers=num_layers,
        )
        self.input_shape = input_shape
        self.output_detector_regions = output_detector_regions
        self.layer_distance_mm = layer_distance_mm
        self.phase_levels = phase_levels

        # 波长转换
        self._wavelength_mm = wavelength_nm * 1e-6  # nm → mm

        # 每层的可学习相位
        self._phases: List[OpticalPhase] = []
        for i in range(num_layers):
            phase_size = (input_shape[0], input_shape[1])
            self._phases.append(OpticalPhase(
                phase_size,
                phase_levels=phase_levels,
            ))

        # 缓存: 前向传播中每一层的场 (用于反向)
        self._forward_cache: List[np.ndarray] = []
        self._detector_energy: Optional[np.ndarray] = None

        # 模拟参数
        self._sim_count = 0

    def set_phases_random(self, seed: int = None):
        """随机初始化所有层的相位"""
        if seed is not None:
            np.random.seed(seed)
        for p in self._phases:
            p.phase = np.random.uniform(0, 2 * np.pi, p._shape).astype(np.float32)

    def set_phase_layer(self, layer_idx: int, phase: np.ndarray):
        """手动设置某一层的相位"""
        if 0 <= layer_idx < len(self._phases):
            self._phases[layer_idx].phase = phase % (2 * np.pi)

    def forward(self, input_field: np.ndarray) -> np.ndarray:
        """光学前向传播 — 对标 D2NN 论文核心算法

        Args:
            input_field: 输入光场 (H, W)，实振幅或复振幅

        Returns:
            detector_energy: 10 个探测器区域的光强 (对标数字 0~9)
        """
        self._forward_count += 1
        self._forward_cache = []

        h, w = self.input_shape
        field = self._prepare_input(input_field)

        # 1. 通过输入层 (第一层相位调制)
        field = self._forward_cache.append(field) or field  # 缓存初始场
        field = field * self._phases[0].complex_transmittance

        # 2. 通过所有隐藏层: 传播 → 相位调制 → 传播 → ...
        for layer_idx in range(1, self.num_layers):
            # 角谱传播
            field = self._angular_spectrum_propagation(
                field, self.layer_distance_mm
            )
            self._forward_cache.append(field)

            # 相位调制
            field = field * self._phases[layer_idx].complex_transmittance

        # 3. 最后一个传播到探测器平面
        field = self._angular_spectrum_propagation(
            field, self.layer_distance_mm * 2.0  # 最后一段可以更长
        )
        self._forward_cache.append(field)

        # 4. 探测器区域能量积分
        intensity = np.abs(field) ** 2
        detector_energy = self._integrate_detector_regions(intensity)
        self._detector_energy = detector_energy

        # 归一化
        total = np.sum(detector_energy)
        if total > 0:
            detector_energy = detector_energy / total

        # 等效 FLOPS 估算
        self._total_flops_equivalent += (
            h * w * np.log2(h * w) * self.num_layers * 10
        )

        return detector_energy

    def backward(self, grad_output: np.ndarray) -> Dict[str, np.ndarray]:
        """光学梯度反向传播 — 伴随方法

        对标在光学硬件上通过共轭波反向传播来实现。

        Args:
            grad_output: 输出探测器处的梯度 (10,)

        Returns:
            {"layer_0": phase_grad, "layer_1": phase_grad, ...}
        """
        if len(self._forward_cache) < self.num_layers + 1:
            return {}

        gradients: Dict[str, np.ndarray] = {}

        # 从最后一个传播段开始，反向传播光场
        final_field = self._forward_cache[-1]
        last_modulated_field = self._forward_cache[-2]

        # 输出探测器能量对最后一层相位的梯度
        # δI/δφ = 2·Im[E*·δE/δφ]
        adjoint = np.zeros_like(final_field, dtype=np.complex128)

        # 简化: 将输出梯度分配到探测器区域
        if self._detector_energy is not None:
            adjoint = self._distribute_gradient_to_field(
                final_field, grad_output
            )

        # 逐层反向传播
        for layer_idx in range(self.num_layers - 1, -1, -1):
            phase = self._phases[layer_idx]

            # 计算相位梯度: δL/δφ = 2·Re[ -j · exp(-jφ) · E_in* · E_adj ]
            if layer_idx == 0:
                input_field_cached = self._forward_cache[0]
            else:
                input_field_cached = self._forward_cache[layer_idx]

            phase_grad = self._compute_phase_gradient(
                input_field_cached,
                phase,
                adjoint,
            )
            phase.set_grad(phase_grad)

            gradients[f"layer_{layer_idx}"] = phase_grad

            # 反向角谱传播 (伴随场)
            if layer_idx > 0:
                adjoint_back = self._angular_spectrum_propagation(
                    adjoint, -self.layer_distance_mm  # 负距离 = 反向
                )
                # 经过上一层的相位
                adjoint = adjoint_back * np.conj(
                    self._phases[layer_idx].complex_transmittance
                )

        return gradients

    def compute_optical_forward(self, input_field: np.ndarray,
                                 num_layers: Optional[int] = None) -> List[np.ndarray]:
        """逐层计算光场传播 — 用于可视化

        Returns:
            每层后的光场强度
        """
        num = num_layers or self.num_layers
        field = self._prepare_input(input_field)

        result = [np.abs(field)]

        field = field * self._phases[0].complex_transmittance
        result.append(np.abs(field))

        for i in range(1, num):
            field = self._angular_spectrum_propagation(
                field, self.layer_distance_mm
            )
            field = field * self._phases[i].complex_transmittance
            result.append(np.abs(field))

        return result

    def update_phases(self, lr: float = 0.01):
        """更新所有相位 — 梯度下降"""
        for phase in self._phases:
            phase.update(lr)

    # ══════════════════════════════════════════════════
    #  核心光学算法
    # ══════════════════════════════════════════════════

    def _angular_spectrum_propagation(self, field: np.ndarray,
                                       distance_mm: float) -> np.ndarray:
        """角谱传播 — 麦克斯韦方程在自由空间中的精确解

        U_out(x,y) = F^{-1}{ F{U_in} · H(fx,fy) }

        其中传递函数:
          H(fx,fy) = exp(j · 2π · z/λ · sqrt(1 - (λ·fx)² - (λ·fy)²))

        对于倏逝波 (λ·f > 1): H = 0 (指数衰减，不传播)

        Args:
            field: 输入复振幅场
            distance_mm: 传播距离 (mm)

        Returns:
            传播后的复振幅场
        """
        field = field.astype(np.complex128)
        h, w = field.shape
        lam = self._wavelength_mm
        dx = self.pixel_size_um * 1e-3  # μm → mm

        # 1. 傅里叶变换到频域
        fft_field = np.fft.fftshift(np.fft.fft2(field))

        # 2. 频域坐标
        fx = np.fft.fftshift(np.fft.fftfreq(w, d=dx))
        fy = np.fft.fftshift(np.fft.fftfreq(h, d=dx))
        FX, FY = np.meshgrid(fx, fy)

        # 3. 传递函数 H
        # α = sqrt(1 - (λ·fx)² - (λ·fy)²)
        # 倏逝波衰减
        lam_f_sq = (lam * FX) ** 2 + (lam * FY) ** 2
        alpha = np.sqrt(np.maximum(1.0 - lam_f_sq, 0.0), dtype=np.float64)

        # H = exp(j · 2π · z/λ · α)
        k = 2 * np.pi / lam
        phase_term = k * distance_mm * alpha
        H = np.exp(1j * phase_term)

        # 倏逝波截止
        H[lam_f_sq >= 1.0] = 0.0

        # 4. 频域相乘 + 逆傅里叶变换
        fft_field = fft_field * H
        result = np.fft.ifft2(np.fft.ifftshift(fft_field))

        return result.astype(np.complex128)

    def _integrate_detector_regions(self, intensity: np.ndarray) -> np.ndarray:
        """探测器区域能量积分

        将输出面分成 N 个等大区域，每区域积分为一个标量。

        Args:
            intensity: 输出面光强分布 (H, W)

        Returns:
            detector_energy: 每个区域的能量 (N,)
        """
        h, w = intensity.shape
        n = self.output_detector_regions

        # 将输出面水平分成 n 等份
        region_width = w // n
        energies = np.zeros(n, dtype=np.float32)

        for i in range(n):
            x_start = i * region_width
            x_end = (i + 1) * region_width if i < n - 1 else w
            energies[i] = np.sum(intensity[:, x_start:x_end])

        return energies

    def _prepare_input(self, input_field: np.ndarray) -> np.ndarray:
        """准备输入光场 — 标准化尺寸 + 转换为复振幅"""
        h, w = self.input_shape
        field = input_field.astype(np.float64)

        # 标准化尺寸
        if field.shape != (h, w):
            field = self._resize_field(field, (h, w))

        # 归一化振幅
        max_val = np.max(np.abs(field))
        if max_val > 0:
            field = field / max_val

        # 转为复振幅 (实振幅 × 平面波)
        return field.astype(np.complex128)

    def _resize_field(self, field: np.ndarray,
                       target_shape: Tuple[int, int]) -> np.ndarray:
        """重采样光场到目标尺寸"""
        h, w = target_shape
        h_in, w_in = field.shape

        # 快速双线性缩放
        row_idx = np.linspace(0, h_in - 1, h).astype(int)
        col_idx = np.linspace(0, w_in - 1, w).astype(int)
        return field[row_idx[:, None], col_idx]

    def _compute_phase_gradient(self, input_field: np.ndarray,
                                  phase: OpticalPhase,
                                  adjoint: np.ndarray) -> np.ndarray:
        """计算相位梯度

        δL/δφ = 2 · Re[ -j · t*(φ) · E_in* · E_adj ]

        其中 t(φ) = exp(jφ) 是复透射率
        """
        t_conj = np.conj(phase.complex_transmittance)
        E_in_conj = np.conj(input_field)

        # 梯度 = 2 * Re[-j * t* * E_in* * E_adj]
        grad = 2.0 * np.real(
            -1j * t_conj * E_in_conj * adjoint
        )
        return grad.astype(np.float32)

    def _distribute_gradient_to_field(self, field: np.ndarray,
                                        detector_grad: np.ndarray) -> np.ndarray:
        """将探测器梯度分配到输出光场"""
        h, w = field.shape
        n = len(detector_grad)
        adjoint = np.zeros_like(field, dtype=np.complex128)

        region_width = w // n
        for i in range(n):
            x_start = i * region_width
            x_end = (i + 1) * region_width if i < n - 1 else w

            # δI/δE = I · [ detector_grad ~ E* ]
            # δL/δE = Σ δL/δI · δI/δE
            region_field = field[:, x_start:x_end]
            adjoint[:, x_start:x_end] = (
                detector_grad[i] * region_field
            )

        return adjoint

    # ══════════════════════════════════════════════════
    #  CIFAR/MNIST 风格分类接口
    # ══════════════════════════════════════════════════

    def classify(self, image: np.ndarray) -> Tuple[int, np.ndarray]:
        """分类—对标 D2NN 论文的 MNIST 手写数字识别"""
        energies = self.forward(image)
        predicted = int(np.argmax(energies))
        return predicted, energies

    def train_step(self, image: np.ndarray, label: int,
                    lr: float = 0.01) -> Dict[str, float]:
        """一步训练—光学反向传播梯度下降"""
        # 前向
        output = self.forward(image)

        # 损失: 交叉熵近似
        target = np.zeros(self.output_detector_regions, dtype=np.float32)
        target[label] = 1.0
        loss = -np.sum(target * np.log(np.maximum(output, 1e-12)))

        predicted = int(np.argmax(output))

        # 反向: 梯度 = output - target (交叉熵梯度)
        grad = output - target

        # 光学反向传播
        grad_out = grad.astype(np.float32)

        # 扩大梯度来源以覆盖整个场
        expanded_grad = np.zeros(self.output_detector_regions, dtype=np.float32)
        expanded_grad[:len(grad_out)] = grad_out[:self.output_detector_regions]

        gradients = self.backward(expanded_grad)

        # 更新相位
        self.update_phases(lr)

        return {"loss": float(loss), "accuracy": float(predicted == label)}

    # ══════════════════════════════════════════════════
    #  光学指纹
    # ══════════════════════════════════════════════════

    @property
    def optical_fingerprint(self) -> str:
        """全部层的联合光学指纹"""
        import hashlib
        parts = []
        for p in self._phases:
            parts.append(p.optical_fingerprint)
        combined = "|".join(parts).encode()
        return hashlib.sha256(combined).hexdigest()[:16]

    def get_statistics(self) -> Dict[str, Any]:
        stats = super().get_statistics()
        stats.update({
            "input_shape": self.input_shape,
            "output_regions": self.output_detector_regions,
            "layer_distance_mm": self.layer_distance_mm,
            "phase_levels": self.phase_levels,
            "fingerprint": self.optical_fingerprint[:8],
            "sim_count": self._sim_count,
        })
        return stats


__all__ = ["D2NNSimulator"]
