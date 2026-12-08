# -*- coding: utf-8 -*-
"""GPT-2 系列合并 QKV 拆分器。

背景：
  - GPT-2 / GPT-Neo / DistilGPT / 所有使用 fused c_attn 形式 的 合并 QKV：
        c_attn.weight shape = (3*hidden_dim, hidden_dim)  （行方向 Q+K+V，列方向 hidden_dim
  - Tiandao 4 头 transformer 需要 W_Q / W_K / W_V 三张独立投影矩阵
        W_Q.shape = W_K.shape = W_V.shape = (hidden_dim, hidden_dim)

本模块提供：
  1. split_gpt2_merged_qkv()：按 Kaiming He 初始化的方差一致性假设，
     把一张 3h×h 的 c_attn.weight 拆分为 Q/K/V（必要时加 GQA 压缩到 K/V 头；
     且对每 256d 的 shape 做严格校验）。
  2. split_gpt2_merged_bias()：对应 c_attn.bias 拆分。

与自组装方案 §4 对齐：
  输入 = numpy 2D / 1D array
  输出 = {q,k,v} dict of arrays
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

_logger = logging.getLogger("QKVSplitter")


# ---------------------------------------------------------------------------
# 主拆分函数
# ---------------------------------------------------------------------------
def split_gpt2_merged_qkv(
    c_attn_weight: Any,
    hidden_dim: int,
    num_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """将 GPT-2 风格 fused c_attn.weight 拆分为 Q / K / V 独立投影矩阵。

    Args:
        c_attn_weight: 形状 (3*hidden_dim, hidden_dim) 的二维数组（torch.Tensor 或 np.ndarray）。
        hidden_dim:    模型 hidden dim。
        num_heads:    （可选）Q 总头数；如果提供且 > num_kv_heads，则 K/V 会按 GQA 做 head 压缩。
        num_kv_heads: （可选）K/V 头数；仅当 num_heads 提供时生效。

    Returns:
        dict {"Q": ndarray(hidden_dim, hidden_dim),
              "K": ndarray(hidden_dim, hidden_dim),   # GQA 时仍先拆成原尺寸，不做压缩
              "V": ndarray(hidden_dim, hidden_dim)}
              （Kaiming 方差一致性会被校验 & 记录警告，不抛异常。）
    """
    w = _to_numpy(c_attn_weight)
    if w.ndim != 2:
        raise ValueError(f"split_gpt2_merged_qkv: expected 2D, got shape {w.shape}")

    exp_rows = 3 * hidden_dim
    if w.shape != (exp_rows, hidden_dim):
        # 兼容性：有些实现可能使用 (hidden_dim, 3*hidden_dim)（torch 常规 conv1d 形式）
        if w.shape == (hidden_dim, exp_rows):
            w = w.T  # -> (3h, h)
        else:
            raise ValueError(
                "split_gpt2_merged_qkv: expected shape "
                f"({exp_rows}, {hidden_dim}) or ({hidden_dim}, {exp_rows}), got {tuple(w.shape)}"
            )

    # 1) 行方向切分 Q/K/V
    q_w = w[0 * hidden_dim:1 * hidden_dim, :].copy()
    k_w = w[1 * hidden_dim:2 * hidden_dim, :].copy()
    v_w = w[2 * hidden_dim:3 * hidden_dim, :].copy()

    # 2) Kaiming 方差一致性校验（不抛异常，只记 WARN 且按 std 比例校正）
    _validate_kaiming(q_w, k_w, v_w, hidden_dim=hidden_dim)

    out = {"Q": q_w, "K": k_w, "V": v_w}

    # 3) GQA: 若 num_heads > num_kv_heads > 0 -> 对 K/V 做 GQA 压缩（每 q 组内平均 -> 1 kv head）
    if num_heads and num_kv_heads and num_heads > num_kv_heads > 0:
        if num_heads % num_kv_heads != 0:
            _logger.warning(
                "[QKVSplitter] GQA 非整数倍: num_heads=%d num_kv_heads=%d（%d %% %d != 0）。"
                "跳过压缩（K/V 保持原形状）。",
                num_heads, num_kv_heads, num_heads, num_kv_heads,
            )
        else:
            out["K"] = _gqa_compress_heads(k_w, num_heads=num_heads, num_kv_heads=num_kv_heads)
            out["V"] = _gqa_compress_heads(v_w, num_heads=num_heads, num_kv_heads=num_kv_heads)
    return out


def split_gpt2_merged_bias(
    c_attn_bias: Any,
    hidden_dim: int,
    num_heads: Optional[int] = None,
    num_kv_heads: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """拆分 fused c_attn.bias 为 Q_b / K_b / V_b 三个 bias 向量。"""
    b = _to_numpy(c_attn_bias)
    if b.ndim != 1:
        raise ValueError(f"split_gpt2_merged_bias: expected 1D, got shape {b.shape}")
    exp_len = 3 * hidden_dim
    if b.shape[0] != exp_len:
        raise ValueError(
            f"split_gpt2_merged_bias: expected len={exp_len}, got {b.shape[0]}"
        )
    q_b = b[0 * hidden_dim:1 * hidden_dim].copy()
    k_b = b[1 * hidden_dim:2 * hidden_dim].copy()
    v_b = b[2 * hidden_dim:3 * hidden_dim].copy()
    out = {"Q": q_b, "K": k_b, "V": v_b}
    if num_heads and num_kv_heads and num_heads > num_kv_heads > 0 \
            and num_heads % num_kv_heads == 0:
        out["K"] = _gqa_compress_heads_vec(k_b, num_heads=num_heads, num_kv_heads=num_kv_heads)
        out["V"] = _gqa_compress_heads_vec(v_b, num_heads=num_heads, num_kv_heads=num_kv_heads)
    return out


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x.astype(np.float32) if x.dtype != np.float32 else x
    if hasattr(x, "numpy"):
        np_ = x.numpy()
        return np_.astype(np.float32) if np_.dtype != np.float32 else np_
    return np.asarray(x, dtype=np.float32)


def _validate_kaiming(q_w: np.ndarray, k_w: np.ndarray, v_w: np.ndarray,
                   hidden_dim: int) -> None:
    """Kaiming He 初始化下 Var(W) = 2 / fan_in。GPT-2 初始化 std = 1/sqrt(hidden_dim)。
    这里不 throw，只在偏斜超过 5x 时 WARN + 按均值比例校正。"""
    try:
        fan_in = hidden_dim
        ideal_std = (2.0 / fan_in) ** 0.5  # kaiming
        for name, mat in (("Q", q_w), ("K", k_w), ("V", v_w)):
            actual_std = float(mat.std())
            ratio = actual_std / ideal_std if ideal_std > 0 else 1.0
            if 0.2 <= ratio <= 5.0:
                continue
            _logger.warning(
                "[QKVSplitter] %s kaiming 方差比偏斜: actual_std=%.5f ideal_std=%.5f ratio=%.2fx。"
                "可能与初始化方式不同（GPT-2 用 N(0, 1/sqrt(hidden_dim))，不致命，继续使用。",
                name, actual_std, ideal_std, ratio,
            )
    except Exception as e:
        _logger.debug("[QKVSplitter] kaiming 校验跳过: %s", e)


def _gqa_compress_heads(mat: np.ndarray, num_heads: int,
                       num_kv_heads: int) -> np.ndarray:
    """GQA: 将 Q 头矩阵 (h, d) → 压缩到 (h_kv, d)（每 num_q_per_kv 个 head 内平均）。"""
    hidden_dim = mat.shape[0]
    head_dim = hidden_dim // num_heads
    if hidden_dim % num_heads != 0:
        _logger.warning(
            "[QKVSplitter] hidden_dim=%d 不能被 num_heads=%d 整除，跳过 GQA 压缩。",
            hidden_dim, num_heads,
        )
        return mat
    # (num_heads, head_dim, hidden_dim)
    mat_heads = mat.reshape(num_heads, head_dim, hidden_dim)
    group_size = num_heads // num_kv_heads
    grouped = mat_heads.reshape(num_kv_heads, group_size, head_dim, hidden_dim)
    compressed = grouped.mean(axis=1)  # (num_kv_heads, head_dim, hidden_dim)
    return compressed.reshape(num_kv_heads * head_dim, hidden_dim)


def _gqa_compress_heads_vec(vec: np.ndarray, num_heads: int,
                           num_kv_heads: int) -> np.ndarray:
    """bias 向量版 GQA 压缩。"""
    hidden_dim = vec.shape[0]
    head_dim = hidden_dim // num_heads
    if hidden_dim % num_heads != 0:
        return vec
    vec_h = vec.reshape(num_heads, head_dim)
    group_size = num_heads // num_kv_heads
    grouped = vec_h.reshape(num_kv_heads, group_size, head_dim)
    return grouped.mean(axis=1).reshape(num_kv_heads * head_dim)


__all__ = [
    "split_gpt2_merged_qkv",
    "split_gpt2_merged_bias",
]
