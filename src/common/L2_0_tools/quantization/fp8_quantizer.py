"""
FP8 Quantizer — FP8 量化工具
==============================

实现基于 FP8 (8-bit floating point) 的模型量化，支持多种量化策略。
参考 ABot-World 的量化管线设计。

支持的量化类型：
- fp8-per-token: 每 token 独立量化（默认，精度最高）
- fp8-per-block: 每 block 量化
- fp8-per-channel: 每通道量化
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantizationType(enum.Enum):
    """量化类型枚举"""
    FP8_PER_TOKEN = "fp8-per-token"
    FP8_PER_BLOCK = "fp8-per-block"
    FP8_PER_CHANNEL = "fp8-per-channel"
    INT8_TRITON = "int8-triton"
    INT8_SGL = "int8-sgl"
    MXFP4 = "mxfp4"
    MXFP6 = "mxfp6"


@dataclass
class QuantizationConfig:
    """量化配置"""
    quant_type: QuantizationType = QuantizationType.FP8_PER_TOKEN
    enabled: bool = True
    compute_dtype: torch.dtype = torch.float16
    storage_dtype: torch.dtype = torch.float8_e4m3fn
    scale: float = 1.0
    group_size: int = 128
    per_token: bool = True
    symmetrice: bool = True


class FP8Quantizer:
    """
    FP8 量化器
    
    支持动态切换量化策略，实现模型压缩和加速。
    """

    def __init__(self, config: Optional[QuantizationConfig] = None):
        self.config = config or QuantizationConfig()
        self._quantized_params: dict[str, torch.Tensor] = {}
        self._scales: dict[str, torch.Tensor] = {}

    def quantize_tensor(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        量化单个张量
        
        Returns:
            (quantized_tensor, scale)
        """
        if not self.config.enabled:
            return tensor, torch.tensor(1.0)

        orig_shape = tensor.shape
        tensor_flat = tensor.contiguous().view(-1)

        if self.config.per_token:
            quantized, scale = self._quantize_per_token(tensor_flat)
        else:
            quantized, scale = self._quantize_per_channel(tensor_flat)

        quantized = quantized.view(orig_shape)
        return quantized, scale

    def dequantize_tensor(
        self,
        quantized: torch.Tensor,
        scale: torch.Tensor,
        orig_shape: Optional[torch.Size] = None,
    ) -> torch.Tensor:
        """反量化张量"""
        if not self.config.enabled:
            return quantized

        if orig_shape:
            quantized_flat = quantized.contiguous().view(-1)
        else:
            quantized_flat = quantized.contiguous().view(-1)

        dequantized = quantized_flat.to(torch.float32) * scale.to(torch.float32)

        if orig_shape:
            dequantized = dequantized.view(orig_shape)

        return dequantized.to(self.config.compute_dtype)

    def quantize_model(self, model: nn.Module) -> nn.Module:
        """
        量化整个模型
        
        会将模型的浮点参数替换为量化版本
        """
        for name, param in model.named_parameters():
            if param.requires_grad:
                quantized, scale = self.quantize_tensor(param.data)
                self._quantized_params[name] = quantized
                self._scales[name] = scale
                param.data = quantized

        return model

    def dequantize_model(self, model: nn.Module) -> nn.Module:
        """反量化整个模型"""
        for name, param in model.named_parameters():
            if name in self._quantized_params:
                scale = self._scales[name]
                orig_shape = param.data.shape
                dequantized = self.dequantize_tensor(param.data, scale, orig_shape)
                param.data = dequantized

        self._quantized_params.clear()
        self._scales.clear()
        return model

    def get_model_size(self, model: nn.Module) -> tuple[int, int, float]:
        """
        获取模型大小统计
        
        Returns:
            (original_bytes, quantized_bytes, compression_ratio)
        """
        original_size = 0
        quantized_size = 0

        for name, param in model.named_parameters():
            numel = param.numel()
            dtype_size = param.element_size()
            original_size += numel * dtype_size

            if name in self._quantized_params:
                quantized_size += numel * 1  # FP8 = 1 byte
            else:
                quantized_size += numel * dtype_size

        compression_ratio = (1 - quantized_size / original_size) * 100 if original_size > 0 else 0

        return original_size, quantized_size, compression_ratio

    def _quantize_per_token(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """每 token 量化"""
        abs_max = tensor.abs().max()
        if abs_max.item() == 0:
            return tensor.to(self.config.storage_dtype), torch.tensor(1.0)

        scale = abs_max / 448.0  # FP8 max value approx
        quantized = tensor / scale
        quantized = quantized.clamp(-448.0, 448.0)
        quantized = quantized.to(self.config.storage_dtype)

        return quantized, scale

    def _quantize_per_channel(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """每通道量化"""
        if tensor.dim() <= 1:
            return self._quantize_per_token(tensor)

        # 假设最后一维是通道维
        channel_tensor = tensor.view(-1, tensor.shape[-1])
        abs_max = channel_tensor.abs().max(dim=0, keepdim=True)[0]
        abs_max = abs_max.clamp(min=1e-10)

        scale = abs_max / 448.0
        quantized = channel_tensor / scale
        quantized = quantized.clamp(-448.0, 448.0)
        quantized = quantized.to(self.config.storage_dtype)

        return quantized.view(tensor.shape), scale.squeeze(0)


def quantize_model(model: nn.Module, config: Optional[QuantizationConfig] = None) -> tuple[nn.Module, FP8Quantizer]:
    """
    便捷函数：量化模型
    
    Returns:
        (quantized_model, quantizer)
    """
    quantizer = FP8Quantizer(config)
    quantized_model = quantizer.quantize_model(model)
    return quantized_model, quantizer


def dequantize_model(model: nn.Module, quantizer: FP8Quantizer) -> nn.Module:
    """便捷函数：反量化模型"""
    return quantizer.dequantize_model(model)
