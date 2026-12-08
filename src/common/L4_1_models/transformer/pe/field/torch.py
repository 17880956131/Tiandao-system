# -*- coding: utf-8 -*-
"""
PE-Field 隐式神经场 — PyTorch 版本
==================================

将 NumPy 实现的 PE-Field 移植到 PyTorch，支持 GPU 加速 + autograd。
对标 PE-Field (arxiv: 2510.20385, ICLR 2026)。

三种变体:
  1. PEFieldMLPTorch        — 4-5层 MLP (Linear+PReLU+residual)
  2. FourierPEFieldTorch    — 随机傅里叶特征映射 (GPU友好 sin/cos)
  3. PEFieldWithScaleTorch  — 多尺度级联 concat[MLP(s·x), MLP(s²·x)]

[P526 归位合并 2026-10-09]
  - 本文件与 mlp.py（NumPy 版）为同一概念 pe_field 的 PyTorch 变体（P371 变体规则），
    同目录归位正确：mlp.py = pe_field:numpy（active），torch.py = pe_field:torch（active）。
  - 归位修复：[P404] 行尾注释曾吞掉 `import torch.nn as nn` → import 即 NameError: nn；
    已拆为独立 import 行。3d.py（PEField3DEncoder）基于 numpy 实现，不依赖本文件。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn  # [P526 归位修复 2026-10-09] 原被 [P404] 行尾注释吞掉 → import 即 NameError: nn
from common.L2_0_tools.device.device_adapter import DeviceAdapter


class PEFieldMLPTorch(nn.Module):
    """PE-Field 隐式神经场 — PyTorch 版本

    4-5 层 MLP (Linear + PReLU + residual)。
    支持 sin/relu/gelu/prelu 多种激活函数。

    Args:
        input_dim: 输入坐标维度 (1=t, 2=(x,y), 3=(x,y,z))
        output_dim: 输出编码维度
        hidden_dim: 隐藏层维度
        num_layers: 网络层数 (4-5层对标论文)
        activation: 激活 ('prelu'/'relu'/'sin'/'gelu')
        use_residual: 残差连接
    """

    def __init__(
        self,
        input_dim: int = 1,
        output_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 4,
        activation: str = "prelu",
        use_residual: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.activation = activation
        self.use_residual = use_residual
        self._encode_count = 0

        for i in range(num_layers):
            d_in = input_dim if i == 0 else hidden_dim
            d_out = hidden_dim
            layer = nn.Linear(d_in, d_out, bias=True)
            act = _make_activation(activation, d_out)
            setattr(self, f"linear_{i}", layer)
            setattr(self, f"act_{i}", act)

        self.output_layer = nn.Linear(hidden_dim, output_dim, bias=True)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """连续坐标 → 高维编码，支持 autograd"""
        self._encode_count += 1

        if x.dim() == 1:
            if self.input_dim == 1:
                x = x.reshape(-1, 1)
            else:
                x = x.reshape(1, -1)
        elif x.dim() == 2 and x.shape[1] != self.input_dim:
            x = x.reshape(-1, self.input_dim)

        h = x.to(dtype=torch.float32)
        for i in range(self.num_layers):
            linear = getattr(self, f"linear_{i}")
            act = getattr(self, f"act_{i}")
            residual = h if (self.use_residual and i > 0) else None
            h = act(linear(h))
            if residual is not None:
                h = h + residual
        return self.output_layer(h)

    def encode_batch(self, coords: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        results = []
        for i in range(0, coords.shape[0], batch_size):
            results.append(self.encode(coords[i : i + batch_size]))
        return torch.cat(results, dim=0)

    def get_statistics(self) -> Dict:
        total_params = sum(p.numel() for p in self.parameters())
        return {
            "input_dim": self.input_dim, "output_dim": self.output_dim,
            "hidden_dim": self.hidden_dim, "num_layers": self.num_layers,
            "activation": self.activation, "total_params": total_params,
            "encode_count": self._encode_count,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)


class FourierPEFieldTorch(PEFieldMLPTorch):
    """随机傅里叶特征 PE-Field — PyTorch 版本

    RFF 映射: x → [sin(2π B x + φ), cos(2π B x + φ)]
    显著增强高频外推能力，GPU 友好的 sin/cos 批量运算。
    """

    def __init__(
        self,
        input_dim: int = 1,
        output_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 4,
        n_fourier_features: int = 64,
        fourier_sigma: float = 1.0,
        activation: str = "prelu",
        **kwargs,
    ):
        self.n_fourier_features = n_fourier_features
        self._original_input_dim = input_dim

        super().__init__(
            input_dim=2 * n_fourier_features,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation=activation,
            **kwargs,
        )

        generator = DeviceAdapter.get_instance().get_generator()
        generator.manual_seed(42)
        B = torch.randn(input_dim, n_fourier_features, generator=generator) * fourier_sigma
        phi = torch.rand(n_fourier_features, generator=generator) * 2 * torch.pi

        self.register_buffer("_B", B, persistent=False)
        self.register_buffer("_fourier_shift", phi, persistent=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = self._original_input_dim

        if x.dim() == 1:
            if orig_dim == 1:
                x = x.reshape(-1, 1)
            else:
                x = x.reshape(1, -1)
        elif x.dim() == 2 and x.shape[1] != orig_dim:
            x = x.reshape(-1, orig_dim)

        projection = x.to(dtype=self._B.dtype) @ self._B + self._fourier_shift
        rff = torch.cat([torch.sin(projection), torch.cos(projection)], dim=1)
        self._encode_count += 1
        return super().encode(rff)


class PEFieldWithScaleTorch(nn.Module):
    """多尺度坐标编码器 — PyTorch 版本

    e(x) = concat[MLP(s·x), MLP(s²·x), ..., MLP(sᵏ·x)]
    每个尺度的 MLP 独立训练，通过 autograd 梯度回传。
    """

    def __init__(
        self,
        input_dim: int = 2,
        output_dim: int = 128,
        num_scales: int = 3,
        scale_factor: float = 2.0,
        hidden_dim: int = 128,
        num_layers: int = 3,
        activation: str = "prelu",
    ):
        super().__init__()
        self.num_scales = num_scales
        self.scale_factor = scale_factor
        self.input_dim = input_dim
        self.output_dim = output_dim

        scale_output_dim = output_dim // num_scales
        self._pad_dim = output_dim - scale_output_dim * num_scales

        self._scales = nn.ModuleList([
            PEFieldMLPTorch(
                input_dim=input_dim, output_dim=scale_output_dim,
                hidden_dim=hidden_dim, num_layers=num_layers,
                activation=activation,
            )
            for _ in range(num_scales)
        ])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        for s in range(self.num_scales):
            mlp = self._scales[s]
            scaled_x = x.to(dtype=torch.float32) * (self.scale_factor ** s)
            parts.append(mlp.encode(scaled_x))

        combined = torch.cat(parts, dim=1)
        if self._pad_dim > 0:
            pad = torch.zeros(
                combined.shape[0], self._pad_dim,
                device=combined.device, dtype=combined.dtype,
            )
            combined = torch.cat([combined, pad], dim=1)
        return combined

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)


class _SinAct(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


def _make_activation(name: str, dim: int) -> nn.Module:
    if name == "sin":
        return _SinAct()
    elif name == "gelu":
        return nn.GELU()
    elif name == "relu":
        return nn.ReLU()
    else:
        return nn.PReLU(dim)


def create_pe_field_torch(
    variant: str = "mlp",
    input_dim: int = 1,
    output_dim: int = 128,
    **kwargs,
) -> nn.Module:
    """创建 PE-Field PyTorch 编码器

    Args:
        variant: "mlp" / "fourier" / "multiscale"
        input_dim: 1 (时间), 2 (空间), 3 (体素)
        output_dim: 输出编码维度
    """
    if variant == "fourier":
        return FourierPEFieldTorch(input_dim=input_dim, output_dim=output_dim, **kwargs)
    elif variant == "multiscale":
        return PEFieldWithScaleTorch(input_dim=input_dim, output_dim=output_dim, **kwargs)
    else:
        return PEFieldMLPTorch(input_dim=input_dim, output_dim=output_dim, **kwargs)


__all__ = [
    "PEFieldMLPTorch", "FourierPEFieldTorch",
    "PEFieldWithScaleTorch", "create_pe_field_torch",
]
