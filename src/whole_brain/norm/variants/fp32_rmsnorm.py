# -*- coding: utf-8 -*-
"""FP32 RMSNorm — 从 ABot-World helios_kernels/fp32_rmsnorm.py 提取

FP32 RMSNorm: 在 float32 下计算 RMSNorm，然后 cast 回原始 dtype。
提升数值精度，适用于 Transformer 中所有 RMSNorm 层。

注意: 需要 PyTorch >= 2.4（使用 torch.nn.functional.rms_norm）

来源: ABot-World-main/wan/modules/helios_kernels/fp32_rmsnorm.py (Apache 2.0)
"""
import torch
import torch.nn as nn


def replace_rmsnorm_with_fp32(model: nn.Module) -> nn.Module:
    """将模型中所有 RMSNorm 替换为 FP32 计算路径。

    Args:
        model: 任意 nn.Module

    Returns:
        修改后的模型（原地修改）
    """
    patched_count = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.RMSNorm):

            def new_forward(self, x):
                return FP32RMSNorm.forward(self, x)

            module.forward = new_forward.__get__(module, module.__class__)
            patched_count += 1
    return model


class FP32RMSNorm(nn.Module):
    """FP32 精度 RMSNorm — 计算在 float32 下进行，输出 cast 回原始 dtype。

    使用方式:
        直接实例化: norm = FP32RMSNorm(normalized_shape=768, eps=1e-6)
        或替换现有 RMSNorm: replace_rmsnorm_with_fp32(model)
    """

    def __init__(self, normalized_shape, eps: float = 1e-6, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        original_dtype = hidden_states.dtype
        hidden_states = nn.functional.rms_norm(
            hidden_states.float(),
            normalized_shape=(hidden_states.shape[-1],),
            weight=self.weight.float(),
            eps=self.eps,
        )
        return hidden_states.to(original_dtype)
