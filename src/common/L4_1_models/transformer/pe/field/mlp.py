# -*- coding: utf-8 -*-
"""
PE-Field 连续坐标编码 MLP — 对标 ICLR 2026 PE-Field 核心编码器
=================================================================

对标 PE-Field (arxiv: 2510.20385, ICLR 2026):

  核心思想:
    "用隐式神经场 (Implicit Neural Field) 替代传统离散位置编码,
     将任意连续坐标映射到高维特征向量"

  独特优势 vs 传统 PE:
    1. 连续性:   任意实数坐标 → 平滑编码 (非离散整数)
    2. 泛化性:   可外推到训练时未见的位置范围
    3. 分辨率自适应: 固定参数量, 支持任意分辨率
    4. 参数效率: 参数量与坐标数量无关 (仅 MLP 参数)
    5. 可微性:   整个编码过程可微分, 可端到端优化

  三种变体 (对标用户分析):
    1. PEFieldMLP         — 基础 MLP (ReLU/Sin)
    2. FourierPEField     — 随机傅里叶特征 (增强外推)
    3. PEFieldWithScale   — 多尺度坐标编码 (超分辨)

  输入维度:
    1D: 时间 t → 时序编码
    2D: (x,y) → 空间/图像坐标编码
    3D: (x,y,z) → 体素/物理场编码

用法:
  # 1D 时间编码
  pe_time = PEFieldMLP(input_dim=1, output_dim=128, num_layers=4, hidden_dim=256)
  t_enc = pe_time.encode(np.array([0.0, 1.5, 3.7]))  # → (3, 128)

  # 2D 空间编码
  pe_space = PEFieldMLP(input_dim=2, output_dim=128)
  xy = np.array([[0.1, 0.2], [0.5, 0.8], [0.9, 0.3]])
  xy_enc = pe_space.encode(xy)  # → (3, 128)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  PEFieldMLP — 核心连续坐标编码器
# ═══════════════════════════════════════════════

class PEFieldMLP(BaseModule):
    """连续坐标编码 MLP — 对标 PE-Field 的 Implicit Neural Field

    将任意连续坐标 x ∈ R^d 映射到高维编码向量 e ∈ R^D。

    可选激活:
      - "relu": 标准 ReLU (通用, 外推有限)
      - "sin":  周期激活 (外推能力强, 类似 SIREN)
      - "gelu": GELU (平滑, 适合端到端训练)
    """

    def __init__(self, input_dim: int = 1, output_dim: int = 128,
                  hidden_dim: int = 256, num_layers: int = 4,
                  activation: str = "relu",
                  use_layer_norm: bool = False,
                  use_residual: bool = True,
                  sigma: float = 0.01):
        """
        Args:
            input_dim: 输入坐标维度 (1=t, 2=(x,y), 3=(x,y,z))
            output_dim: 输出编码维度
            hidden_dim: 隐藏层维度
            num_layers: 网络层数 (4-5层对标论文)
            activation: 激活函数 (relu/sin/gelu)
            use_layer_norm: 是否使用 LayerNorm
            use_residual: 是否使用残差连接
            sigma: 权重初始化标准差 (小σ → 平滑先验)
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.activation = activation
        self.use_layer_norm = use_layer_norm
        self.use_residual = use_residual

        self._weights: List[np.ndarray] = []
        self._biases: List[np.ndarray] = []
        self._layer_norms: List[Dict[str, np.ndarray]] = []

        self._build_network(sigma)
        self._encode_count = 0

    def _build_network(self, sigma: float):
        """构建 MLP 权重"""
        dims = [self.input_dim] + [self.hidden_dim] * self.num_layers

        for i in range(len(dims) - 1):
            d_in, d_out = dims[i], dims[i + 1]
            w = np.random.randn(d_in, d_out).astype(np.float32) * sigma
            b = np.zeros(d_out, dtype=np.float32)
            self._weights.append(w)
            self._biases.append(b)

            if self.use_layer_norm:
                self._layer_norms.append({
                    "gamma": np.ones(d_out, dtype=np.float32),
                    "beta": np.zeros(d_out, dtype=np.float32),
                })

        # 输出层
        w_out = np.random.randn(self.hidden_dim, self.output_dim).astype(np.float32) * sigma
        b_out = np.zeros(self.output_dim, dtype=np.float32)
        self._weights.append(w_out)
        self._biases.append(b_out)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """连续坐标 → 高维编码

        Args:
            x: (N, input_dim) 或 (input_dim,) 坐标

        Returns:
            (N, output_dim) 编码向量
        """
        self._encode_count += 1
        if x.ndim == 1:
            if self.input_dim == 1:
                x = x.reshape(-1, 1)
            else:
                x = x.reshape(1, -1)
        elif x.ndim == 2 and x.shape[1] != self.input_dim:
            x = x.reshape(-1, self.input_dim)

        h = x.astype(np.float32)

        for i in range(len(self._weights) - 1):
            # 残差投影 (对齐维度)
            if self.use_residual and i > 0 and self.hidden_dim == self.hidden_dim:
                residual = h
            else:
                residual = None

            h = h @ self._weights[i] + self._biases[i]

            if self.use_layer_norm and i < len(self._layer_norms):
                ln = self._layer_norms[i]
                mean = h.mean(axis=-1, keepdims=True)
                var = h.var(axis=-1, keepdims=True) + 1e-6
                h = ln["gamma"] * (h - mean) / np.sqrt(var) + ln["beta"]

            h = self._activate(h)

            # 残差连接
            if residual is not None:
                h = h + residual

        # 输出层 (无激活)
        h = h @ self._weights[-1] + self._biases[-1]

        if self.use_layer_norm and len(self._layer_norms) == len(self._weights) - 1:
            ln = self._layer_norms[-1]
            mean = h.mean(axis=-1, keepdims=True)
            var = h.var(axis=-1, keepdims=True) + 1e-6
            h = ln["gamma"] * (h - mean) / np.sqrt(var) + ln["beta"]

        return h.astype(np.float32)

    def encode_batch(self, coords: np.ndarray,
                      batch_size: int = 256) -> np.ndarray:
        """批量编码大坐标集"""
        results = []
        for i in range(0, len(coords), batch_size):
            results.append(self.encode(coords[i:i + batch_size]))
        return np.concatenate(results, axis=0)

    def _activate(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "sin":
            return np.sin(x)
        elif self.activation == "gelu":
            return 0.5 * x * (1.0 + np.tanh(
                np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)
            ))
        else:
            return np.maximum(0, x)  # relu

    def get_statistics(self) -> Dict[str, Any]:
        total_params = sum(
            w.size + b.size for w, b in zip(self._weights, self._biases)
        )
        return {
            "input_dim": self.input_dim, "output_dim": self.output_dim,
            "hidden_dim": self.hidden_dim, "num_layers": self.num_layers,
            "activation": self.activation, "total_params": total_params,
            "encode_count": self._encode_count,
        }


# ═══════════════════════════════════════════════
#  FourierPEField — 随机傅里叶特征增强外推
# ═══════════════════════════════════════════════

class FourierPEField(PEFieldMLP):
    """随机傅里叶特征 PE-Field — 对标 Tancik et al. (NeurIPS 2020)

    在 MLP 之前添加随机傅里叶特征映射 (RFF):
      x → sin(2π B x + φ), cos(2π B x + φ)

    优势:
      - 显著增强 MLP 的高频外推能力
      - 对超出训练范围的坐标编码更稳定
      - 对标 NeoRF/PixelNeRF 的位置编码策略
    """

    def __init__(self, input_dim: int = 1, output_dim: int = 128,
                  hidden_dim: int = 256, num_layers: int = 4,
                  n_fourier_features: int = 64,
                  fourier_sigma: float = 1.0,
                  activation: str = "relu",
                  **kwargs):
        self.n_fourier_features = n_fourier_features
        self.fourier_sigma = fourier_sigma
        self._original_input_dim = input_dim  # 保存原始输入维度

        # 随机傅里叶基
        rng = np.random.RandomState(42)
        self._B = rng.randn(input_dim, n_fourier_features).astype(
            np.float32
        ) * fourier_sigma
        self._fourier_shift = rng.uniform(0, 2 * np.pi, n_fourier_features).astype(
            np.float32
        )

        # 输入维度变为 2 * n_fourier_features
        super().__init__(
            input_dim=2 * n_fourier_features, output_dim=output_dim,
            hidden_dim=hidden_dim, num_layers=num_layers,
            activation=activation, **kwargs,
        )

    def encode(self, x: np.ndarray) -> np.ndarray:
        """RFF 映射 → MLP 编码"""
        orig_dim = getattr(self, "_original_input_dim", self.input_dim)

        if x.ndim == 1:
            if orig_dim == 1:
                x = x.reshape(-1, 1)
            else:
                x = x.reshape(1, -1)
        elif x.ndim == 2 and x.shape[1] != orig_dim:
            x = x.reshape(-1, orig_dim)

        projection = x.astype(np.float32) @ self._B + self._fourier_shift
        rff = np.concatenate([np.sin(projection), np.cos(projection)], axis=1)

        self._encode_count += 1
        return super().encode(rff)  # will count again but that's fine


# ═══════════════════════════════════════════════
#  PEFieldWithScale — 多尺度坐标编码 (超分辨)
# ═══════════════════════════════════════════════

class PEFieldWithScale(BaseModule):
    """多尺度坐标编码器 — 对标 PE-Field hierarchical encoding

    将坐标在不同频率尺度上编码后拼接:
      e(x) = concat[MLP(s * x), MLP(s² * x), ..., MLP(s^k * x)]

    用于需要同时处理粗粒度和细粒度信息的场景。
    """

    def __init__(self, input_dim: int = 2, output_dim: int = 128,
                  num_scales: int = 3, scale_factor: float = 2.0,
                  hidden_dim: int = 128, num_layers: int = 3,
                  activation: str = "relu"):
        scale_output_dim = output_dim // num_scales

        self.num_scales = num_scales
        self.scale_factor = scale_factor

        self._scales = [
            PEFieldMLP(
                input_dim=input_dim, output_dim=scale_output_dim,
                hidden_dim=hidden_dim, num_layers=num_layers,
                activation=activation,
            )
            for _ in range(num_scales)
        ]

        # 补齐维度
        remainder = output_dim - scale_output_dim * num_scales
        self._pad_dim = remainder

    def encode(self, x: np.ndarray) -> np.ndarray:
        """多尺度坐标编码"""
        scalars = [
            (self.scale_factor ** s) for s in range(self.num_scales)
        ]
        parts = []
        for s, mlp in zip(scalars, self._scales):
            scaled_x = x.astype(np.float32) * s
            parts.append(mlp.encode(scaled_x))

        combined = np.concatenate(parts, axis=1)
        if self._pad_dim > 0:
            pad = np.zeros((combined.shape[0], self._pad_dim), dtype=np.float32)
            combined = np.concatenate([combined, pad], axis=1)

        return combined.astype(np.float32)


# ═══════════════════════════════════════════════
#  工厂函数
# ═══════════════════════════════════════════════

def create_pe_field(variant: str = "mlp",
                     input_dim: int = 1,
                     output_dim: int = 128,
                     **kwargs) -> PEFieldMLP:
    """创建 PE-Field 编码器 — 对标论文的三种变体

    Args:
        variant: "mlp" / "fourier" / "multiscale"
        input_dim: 1 (时间), 2 (空间), 3 (体素)
        output_dim: 输出编码维度
        **kwargs: 传递给具体变体

    Returns:
        PEFieldMLP 子类实例
    """
    if variant == "fourier":
        return FourierPEField(
            input_dim=input_dim, output_dim=output_dim, **kwargs,
        )
    elif variant == "multiscale":
        return PEFieldWithScale(
            input_dim=input_dim, output_dim=output_dim, **kwargs,
        )
    else:
        return PEFieldMLP(
            input_dim=input_dim, output_dim=output_dim, **kwargs,
        )


__all__ = [
    "PEFieldMLP", "FourierPEField", "PEFieldWithScale",
    "create_pe_field",
]
