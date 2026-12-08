"""因果RoPE与KV Cache — 从 ABot-World CausalWanModel 提取的纯函数组件

提供独立于 Wan 2.2 生态的因果旋转位置编码和 KV Cache 管理工具。
可直接接入天道的 FlowStateAttention 等时序模块。

提取自: ABot-World-main/wan/modules/causal_model.py (Apache 2.0)
         - causal_rope_apply (L65-L107)
         - relative_rope_apply (L135-L167)
         - freqs_at (L170-L178)
         - Relative RoPE cache (L114-L131)
适配: 移除 ABot-World 特定日志/checkpoint逻辑, 通用化接口
"""

import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn


# ═══════════════════════════════════════════════
# 纯函数: 频率计算 + RoPE应用 (无外部依赖)
# ═══════════════════════════════════════════════

def freqs_at(indices, dim: int, theta: float = 10000.0, device: str = "cpu") -> torch.Tensor:
    """计算指定位置的 RoPE 复数频率

    Args:
        indices: 位置索引列表 [N]
        dim: 频率维度（必须为偶数）
        theta: RoPE 基频（默认 10000）
        device: 目标设备

    Returns:
        complex64 复数频率张量 [N, dim//2]
    """
    assert dim % 2 == 0, f"dim must be even, got {dim}"
    t = torch.tensor(indices, dtype=torch.float64, device=device)
    freqs = torch.outer(
        t,
        1.0 / torch.pow(theta, torch.arange(0, dim, 2, device=device, dtype=torch.float64).div(dim)),
    )
    return torch.polar(torch.ones_like(freqs), freqs)


@torch.amp.autocast("cuda", enabled=False)
def causal_rope_apply(
    x: torch.Tensor,
    grid_sizes: torch.Tensor,
    freqs: torch.Tensor,
    start_frame: int = 0,
) -> torch.Tensor:
    """因果 RoPE — 在时间维上加入起始帧偏移

    用于推理时逐帧累积：每次新 block 的帧从 start_frame 开始编号，
    而非使用绝对帧号。

    Args:
        x: 输入张量 [B, L, C]
        grid_sizes: 每帧的 (F, H, W) 网格 [B, 3]
        freqs: RoPE 频率表 [dim//2]
        start_frame: 起始帧偏移（推理时 = 已生成的帧数）

    Returns:
        RoPE 编码后的张量 [B, L, C]
    """
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        x_i = torch.view_as_complex(
            x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        )
        freqs_i = torch.cat(
            [
                freqs[0][start_frame : start_frame + f]
                .view(f, 1, 1, -1)
                .expand(f, h, w, -1),
                freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(seq_len, 1, -1)

        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)

    return torch.stack(output).float()


# Relative RoPE 频率缓存
_REL_FREQS_I_CACHE: dict = {}


def _get_relative_freqs_i(freqs, f, h, w, t_index, device):
    """获取相对 RoPE 频率（带缓存）"""
    c = int(freqs.size(1))
    cache_key = (int(f), int(h), int(w), tuple(t_index.tolist()), c, str(device))
    cached = _REL_FREQS_I_CACHE.get(cache_key)
    if cached is not None:
        return cached

    freqs_split = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    freqs_i = (
        torch.cat(
            [
                freqs_split[0][t_index].view(f, 1, 1, -1).expand(f, h, w, -1),
                freqs_split[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                freqs_split[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        )
        .reshape(f * h * w, 1, -1)
        .to(torch.complex64)
    )
    _REL_FREQS_I_CACHE[cache_key] = freqs_i
    return freqs_i


@torch.amp.autocast("cuda", enabled=False)
def relative_rope_apply(
    x: torch.Tensor,
    grid_sizes: torch.Tensor,
    freqs: torch.Tensor,
    frame_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """相对 RoPE — KV cache 推理时保持窗口内坐标稳定

    KV cache 推理会淘汰旧帧。相对 RoPE 在缓存中保留原始 key，
    每次对可见窗口重新应用 RoPE，使 query 和 key 共享稳定的局部坐标，
    避免绝对帧号无限增长导致位置漂移。

    Args:
        x: 输入张量 [B, L, C]
        grid_sizes: 每帧的 (F, H, W) 网格
        freqs: RoPE 频率表
        frame_indices: 自定义帧索引（None = 自动 0..f-1）

    Returns:
        RoPE 编码后的张量
    """
    n = x.size(2)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        x_i = torch.view_as_complex(
            x[i, :seq_len].to(torch.float32).reshape(seq_len, n, -1, 2)
        )

        if frame_indices is None:
            t_index = torch.arange(f, device=x.device, dtype=torch.long)
        else:
            t_index = frame_indices[:f].to(device=x.device, dtype=torch.long)

        # Echo-style: 局部窗口内帧 ID, max = local_attn_size - 1
        t_index = torch.clamp(t_index, min=0, max=20)

        freqs_i = _get_relative_freqs_i(freqs, f, h, w, t_index, x.device)

        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)

    return torch.stack(output).float()


# ═══════════════════════════════════════════════
# KV Cache 管理工具
# ═══════════════════════════════════════════════

class KVCacheCausalRope:
    """简单 KV Cache 管理器

    管理因果注意力的 Key/Value 缓存，支持:
    - append: 追加新 block 的 K/V
    - evict: 淘汰超出窗口的旧帧
    - get_window: 获取当前可见窗口

    示例:
        cache = KVCache(window_size=21, head_dim=64, num_heads=8)
        cache.append(k_new, v_new, num_frames=4)
        k_window, v_window = cache.get_window()
    """

    def __init__(self, window_size: int = 21, head_dim: int = 64, num_heads: int = 8):
        self.window_size = window_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self._k_cache: list = []
        self._v_cache: list = []
        self._total_frames = 0

    def append(self, k: torch.Tensor, v: torch.Tensor, num_frames: int = 1):
        """追加新 block 的 K/V"""
        self._k_cache.append(k)
        self._v_cache.append(v)
        self._total_frames += num_frames
        self._evict()

    def _evict(self):
        """淘汰超出窗口大小的旧帧"""
        while self._total_frames > self.window_size and len(self._k_cache) > 1:
            self._k_cache.pop(0)
            self._v_cache.pop(0)
            # 简单估计：每 block 约 4 帧
            self._total_frames = max(0, self._total_frames - 4)

    def get_window(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取当前可见窗口的 K/V（沿 seq 维度拼接）"""
        if not self._k_cache:
            return None, None
        k = torch.cat(self._k_cache, dim=1)
        v = torch.cat(self._v_cache, dim=1)
        return k, v

    def reset(self):
        """清空缓存"""
        self._k_cache.clear()
        self._v_cache.clear()
        self._total_frames = 0

    @property
    def total_frames(self) -> int:
        return self._total_frames


def create_causal_mask(seq_len: int, block_size: int = 4) -> torch.Tensor:
    """创建因果注意力 mask

    生成 block-wise causal mask: 每个 block 只能看到当前及之前的 block。

    Args:
        seq_len: 序列长度
        block_size: 每 block 的 token 数（视频中 = 一帧的 patch 数）

    Returns:
        下三角 mask [seq_len, seq_len]
    """
    num_blocks = (seq_len + block_size - 1) // block_size
    block_mask = torch.tril(torch.ones(num_blocks, num_blocks))
    # 扩展为 token 级 mask
    mask = block_mask.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
    return mask[:seq_len, :seq_len]


def apply_causal_mask(
    attn_scores: torch.Tensor,
    seq_len: int,
    block_size: int = 4,
    mask_value: float = float("-inf"),
) -> torch.Tensor:
    """应用因果 mask 到注意力分数

    Args:
        attn_scores: [B, H, L, L]
        seq_len: 实际序列长度
        block_size: 因果 block 大小
        mask_value: mask 填充值

    Returns:
        masked attention scores
    """
    mask = create_causal_mask(seq_len, block_size).to(attn_scores.device)
    return attn_scores.masked_fill(mask == 0, mask_value)
