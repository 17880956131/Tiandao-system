# -*- coding: utf-8 -*-
"""Flash Attention 自动检测与加速模块

参考 microGPT 的 Flash Attention 自动降级模式:
  1. 检测 PyTorch ≥ 2.0 的原生 scaled_dot_product_attention
  2. 不支持时回退到手动 softmax attention
  3. 提供因果掩码自动生成 + dropout 支持

从 microGPT gpt.py:32-67 提取设计模式，适配天道系统。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import logging
_logger = logging.getLogger(__name__)


_FLASH_AVAILABLE: Optional[bool] = None
_FUSED_ADAMW_AVAILABLE: Optional[bool] = None


def is_flash_available() -> bool:
    """检测当前 PyTorch 是否支持原生 Flash Attention

    PyTorch 2.0+ 内置 torch.nn.functional.scaled_dot_product_attention,
    自动选择最优后端（FlashAttention-2 > Memory-Efficient > Math）。
    """
    global _FLASH_AVAILABLE
    if _FLASH_AVAILABLE is None:
        _FLASH_AVAILABLE = hasattr(F, 'scaled_dot_product_attention')
    return _FLASH_AVAILABLE


def is_fused_adamw_available() -> bool:
    global _FUSED_ADAMW_AVAILABLE
    if _FUSED_ADAMW_AVAILABLE is None:
        try:
            import inspect
            _FUSED_ADAMW_AVAILABLE = (
                'fused' in inspect.signature(torch.optim.AdamW).parameters
            )
        except Exception as e:
            _logger.debug("is_fused_adamw_available 执行失败: %s", e)
            _FUSED_ADAMW_AVAILABLE = False
    return _FUSED_ADAMW_AVAILABLE


def causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_p: float = 0.0,
    training: bool = True,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """因果自注意力 — 自动选择最优实现

    如果支持 Flash Attention: 使用 F.scaled_dot_product_attention(is_causal=True)
    否则: 回退到手动 QK^T + softmax + V

    Args:
        query:  (B, nhead, T, hsize)
        key:    (B, nhead, T, hsize)
        value:  (B, nhead, T, hsize)
        dropout_p: dropout 概率
        training: 是否训练模式
        scale: 缩放因子，默认 1/√d_k

    Returns:
        (B, nhead, T, hsize) attention 输出
    """
    if is_flash_available():
        return F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=None,
            dropout_p=dropout_p if training else 0.0,
            is_causal=True,
            scale=scale,
        )

    B, nhead, T, hsize = query.shape
    if scale is None:
        scale = 1.0 / math.sqrt(hsize)

    att = (query @ key.transpose(-2, -1)) * scale
    causal_mask = torch.tril(torch.ones(T, T, device=query.device)).view(1, 1, T, T)
    att = att.masked_fill(causal_mask == 0, float('-inf'))
    att = F.softmax(att, dim=-1)
    att = F.dropout(att, p=dropout_p, training=training)
    att = att.masked_fill(torch.isnan(att), 0.0)
    return att @ value


def get_optimizer_info() -> dict:
    return {
        "flash_attention": is_flash_available(),
        "fused_adamw": is_fused_adamw_available(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


def create_optimizer_with_fused(
    params,
    lr: float,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.999),
    device_type: str = "cpu",
):
    """创建优化器，自动选择 fused AdamW（参考 microGPT）

    Args:
        params: 模型参数
        lr: 学习率
        weight_decay: 权重衰减
        betas: Adam betas
        device_type: 设备类型（cpu/cuda）

    Returns:
        torch.optim.AdamW
    """
    use_fused = is_fused_adamw_available() and device_type == 'cuda'
    extra_args = {'fused': True} if use_fused else {}
    return torch.optim.AdamW(params, lr=lr, betas=betas,
                             weight_decay=weight_decay, **extra_args)
