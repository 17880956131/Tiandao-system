# -*- coding: utf-8 -*-
"""Triton 内核共享工具 — 从 ABot-World helios_kernels/utils.py 提取

提供 calculate_settings (Triton BLOCK_SIZE/num_warps 自适应计算) 和
torch_gpu_device (GPU上下文管理), 供 Flash RoPE / Flash Norm 等内核使用。

CPU 环境下自动降级。

来源: ABot-World-main/wan/modules/helios_kernels/utils.py (Apache 2.0)
"""
from contextlib import nullcontext

import torch

try:
    import triton
    MAX_FUSED_SIZE: int = 65536
    next_power_of_2 = triton.next_power_of_2
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def calculate_settings(n: int) -> tuple[int, int]:
    """根据维度 n 自适应计算 Triton BLOCK_SIZE 和 num_warps"""
    if not _HAS_TRITON:
        return min(n, 1024), 4
    BLOCK_SIZE = next_power_of_2(n)
    if BLOCK_SIZE > MAX_FUSED_SIZE:
        raise RuntimeError(
            f"Cannot launch Triton kernel since n = {n} exceeds "
            f"the maximum CUDA blocksize = {MAX_FUSED_SIZE}."
        )
    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8
    return BLOCK_SIZE, num_warps


def torch_gpu_device(device):
    """GPU 设备上下文管理器 (多GPU时用 torch.cuda.device, 否则 nullcontext)"""
    try:
        if torch.cuda.device_count() > 1:
            return torch.cuda.device(device)
    except Exception as e:
        import logging
        logging.getLogger("whole_brain._triton_utils").debug("GPU设备检测失败，使用CPU: %s", e)
    return nullcontext()
