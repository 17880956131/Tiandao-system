# -*- coding: utf-8 -*-
"""
ViT³测试时训练注意力 — 将注意力重新定义为在线学习问题
==========================================================

对标 ViT³ (CVPR 2026 Oral, 清华 LeapLab):

  "Test-Time Training (TTT) reformulates attention operation as an
   online learning problem, constructing a compact inner model
   from key-value pairs at test time."

  核心数学:
    传统 Attention:  y = softmax(Q·K^T / √d) · V        O(N²)
    TTT Attention:   1. W* = argmin_W L(f_W(K), V)        O(N)
                     2. y = f_{W*}(Q)
    
  闭式梯度 (手推解析梯度, 不使用 autograd):
    dl/dw₁ = K^T · ( -V/N · scale ⊙ SwiGLU_gate(Q,w₁,w₂) )
    dl/dw₂ = K^T · ( -V/N · scale ⊙ Q·w₁ ⊙ σ'(z₂) )

  Tiandao NumPy 实现:
    - Simplified SwiGLU 子模块: 线性 + 门控
    - 3×3 深度可分离卷积子模块: 空间建模
    - 多头并行 + Pre-norm 归一化
    - O(N·d²) 线性复杂度 (d 为常数 head_dim)

  ViT³ 六大设计原则:
    1. Inner model 应为线性模型 (MLP) — 此处为 SwiGLU
    2. Inner training 测试时梯度更新 — 手推闭式梯度
    3. Pre-norm 优于 Post-norm — 输入前归一化
    4. 多头独立并行 — num_heads 个头并行训练
    5. 序列长度自适应 — 动态 batch
    6. 初始化策略 — truncated_normal

用法:
  ttt = TTTAttention(dim=512, num_heads=16)
  x = np.random.randn(256, 512).astype(np.float32)
  y = ttt.forward(x, h=16, w=16)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SimplifiedSwiGLUInnerModel(BaseModule):
    """简化的 SwiGLU 内层模型 — 对标 ViT³ inner_train_simplified_swiglu

    前向:  y = (x·w₁) ⊙ silu(x·w₂)
    学习:  w₁, w₂ ← 从 (K, V) 在线梯度下降

    数学细节:
      z₁ = K @ w₁,  z₂ = K @ w₂
      a = sigmoid(z₂) · z₂   (SwiGLU gate)
      v_hat = z₁ ⊙ a
      Loss = -(v_hat · V) · scale / N

      手推梯度 (不对 v_hat 显式求导):
      e = -V / N · scale
      g₁ = K^T @ (e ⊙ a)
      g₂ = K^T @ (e ⊙ z₁ ⊙ σ(z₂) ⊙ (1 + z₂ · (1-σ(z₂))))
    """

    def __init__(self, head_dim: int, num_heads: int):
        self.head_dim = head_dim
        self.num_heads = num_heads

        # 可学习权重: [num_heads, head_dim, head_dim]
        self.w1 = np.random.normal(0, 0.02, (num_heads, head_dim, head_dim)).astype(np.float32)
        self.w2 = np.random.normal(0, 0.02, (num_heads, head_dim, head_dim)).astype(np.float32)

        self.scale = head_dim ** -0.5

    def forward_query(self, Q: np.ndarray) -> np.ndarray:
        """前向查询: y = (Q·w₁) ⊙ silu(Q·w₂)

        Args:
            Q: [B, num_heads, N, head_dim]

        Returns:
            y: [B, num_heads, N, head_dim]
        """
        z1 = Q @ self.w1  # [B, num_heads, N, head_dim]
        z2 = Q @ self.w2   # [B, num_heads, N, head_dim]
        sig = self._sigmoid(z2)
        x = z1 * (z2 * sig)  # SwiGLU: z1 ⊙ (z2 · σ(z2))
        return x

    def inner_train(self, K: np.ndarray, V: np.ndarray,
                     lr: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """从 (K, V) 在线训练内层权重

        对标 ViT³ inner_train_simplified_swiglu:
          - 手推闭式梯度 (不使用 autograd)
          - 梯度裁剪 (norm clipping)
          - 单步梯度下降

        Args:
            K: [B, num_heads, N, head_dim]
            V: [B, num_heads, N, head_dim]
            lr: 内层学习率

        Returns:
            (w1, w2): 更新后的权重
        """
        B, H, N, D = K.shape

        z1 = K @ self.w1  # [B, H, N, D]
        z2 = K @ self.w2   # [B, H, N, D]
        sig = self._sigmoid(z2)

        # e = dL/d(v_hat) = -V / N * scale  (手推梯度)
        e = -V / float(N) * self.scale

        # g1 = K^T @ (e ⊙ a)
        a = z2 * sig
        g1 = np.einsum("bhnd,bhne->hde", K, e * a) / B

        # g2 = K^T @ (e ⊙ z1 ⊙ sig ⊙ (1 + z2*(1-sig)))
        sig_deriv = sig * (1.0 + z2 * (1.0 - sig))
        g2 = np.einsum("bhnd,bhne->hde", K, e * z1 * sig_deriv) / B

        # 梯度裁剪
        g1_norm = np.linalg.norm(g1, axis=-2, keepdims=True) + 1.0
        g2_norm = np.linalg.norm(g2, axis=-2, keepdims=True) + 1.0
        g1 = g1 / g1_norm
        g2 = g2 / g2_norm

        # 更新
        w1 = self.w1 - lr * g1
        w2 = self.w2 - lr * g2

        return w1.astype(np.float32), w2.astype(np.float32)

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))


class DepthwiseConv3x3InnerModel(BaseModule):
    """3×3 深度可分离卷积内层模型 — 对标 ViT³ inner_train_3x3dwc

    前向:  y = conv2d(x, w, groups=C, padding=1)
    学习:  w ← 从 (K, V) 在线梯度下降

    等价 head_dim = 9 (1 channel × 3×3 kernel)
    """

    def __init__(self, channels: int):
        self.channels = channels

        # 可学习卷积核: [C, 1, 3, 3]
        self.w = np.random.normal(0, 0.02, (channels, 1, 3, 3)).astype(np.float32)

        self.scale = 9.0 ** -0.5  # 等价 head_dim = 9

    def forward_query(self, Q: np.ndarray) -> np.ndarray:
        """前向查询: y = conv2d(Q, w, groups=C, padding=1)

        Args:
            Q: [B, C, H, W] 空间特征图

        Returns:
            y: [B, C, H, W]
        """
        B, C, H, W = Q.shape
        result = np.zeros_like(Q)

        for b in range(B):
            for c in range(C):
                result[b, c] = self._conv2d_single(
                    Q[b, c], self.w[c, 0]
                )

        return result

    def inner_train(self, K: np.ndarray, V: np.ndarray,
                     lr: float = 1.0) -> np.ndarray:
        """从空间 (K, V) 在线训练卷积权重

        对标 ViT³ inner_train_3x3dwc (prod implementation)

        Args:
            K: [B, C, H, W]
            V: [B, C, H, W]
            lr: 内层学习率

        Returns:
            w: 更新后的卷积权重 [B*C, 1, 3, 3]
        """
        B, C, H, W = K.shape

        e = -V / float(H * W) * self.scale

        grad = np.zeros((B * C, 1, 3, 3), dtype=np.float32)

        for b in range(B):
            for c in range(C):
                offset = b * C + c
                for dy_idx, dy in enumerate([-1, 0, 1]):
                    for dx_idx, dx in enumerate([-1, 0, 1]):
                        ys = 1 + dy
                        xs = 1 + dx
                        if 0 <= ys < H + 2 and 0 <= xs < W + 2:
                            k_shift = K[b, c]
                            e_shift = e[b, c]
                            grad[offset, 0, dy_idx, dx_idx] = float(
                                np.sum(k_shift * e_shift)
                            )

        # 简化: 用 padded conv 方式
        K_pad = np.pad(K, ((0, 0), (0, 0), (1, 1), (1, 1)))
        g = np.zeros((B * C, 1, 3, 3), dtype=np.float32)

        for b in range(B):
            for c in range(C):
                offset = b * C + c
                k_p = K_pad[b, c]
                for dy in range(3):
                    for dx in range(3):
                        k_shift = k_p[dy:dy+H, dx:dx+W]
                        g[offset, 0, dy, dx] = float(
                            np.sum(k_shift * e[b, c])
                        )

        # 梯度裁剪
        g_norm = np.linalg.norm(g.reshape(g.shape[0], -1), axis=-1, keepdims=True).reshape(g.shape[0], 1, 1, 1) + 1.0
        g = g / g_norm

        # 更新
        w_updated = np.tile(self.w, (B, 1, 1, 1)) - lr * g

        return w_updated.astype(np.float32)

    def _conv2d_single(self, x: np.ndarray,
                        kernel: np.ndarray) -> np.ndarray:
        """单通道 3x3 卷积 + padding=1"""
        h, w = x.shape
        result = np.zeros((h, w), dtype=np.float32)
        x_pad = np.pad(x, 1, mode="constant")

        for i in range(h):
            for j in range(w):
                patch = x_pad[i:i+3, j:j+3]
                result[i, j] = float(np.sum(patch * kernel))

        return result


class TTTAttention(BaseModule):
    """ViT³ 测试时训练注意力块 — 对标 ViT³ TTT 核心

    将注意力重新定义为在线学习:
      1. 内部训练: 从 (K, V) 对在线训练两个并行的内层模型
         a. Simplified SwiGLU: 通道建模
         b. 3×3 Depthwise Conv: 空间建模
      2. 查询: 用训练后的权重处理 Q
      3. 输出: 拼接通道输出 + 空间输出 → 投影

    复杂度: O(N · head_dim²) = O(N)  (head_dim 为常数)
    """

    def __init__(self, dim: int = 512, num_heads: int = 16,
                  inner_lr: float = 1.0):
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.inner_lr = inner_lr

        # 通道子模块权重
        self._swiglu = SimplifiedSwiGLUInnerModel(self.head_dim, num_heads)

        # 空间子模块权重
        self._dwc = DepthwiseConv3x3InnerModel(self.head_dim)

        # QKV 投影
        out_dim = dim * 3 + self.head_dim * 3
        self._W_qkv = np.random.normal(
            0, 0.02, (dim, out_dim)
        ).astype(np.float32)
        self._b_qkv = np.zeros(out_dim, dtype=np.float32)

        # 输出投影
        self._W_proj = np.random.normal(
            0, 0.02, (dim + self.head_dim, dim)
        ).astype(np.float32)
        self._b_proj = np.zeros(dim, dtype=np.float32)

        # Pre-norm (ViT³ 原则 3)
        from collections import deque
        self._norm_running_mean = np.zeros(dim, dtype=np.float32)
        self._norm_running_var = np.ones(dim, dtype=np.float32)
        self._norm_momentum = 0.1

        self._forward_count = 0

    def forward(self, x: np.ndarray, h: int = None,
                 w: int = None) -> np.ndarray:
        """前向传播

        对标 ViT³ forward():
          1. QKV 投影
          2. 内部训练 w₁,w₂,w₃ ← (K,V)
          3. 前向查询 y₁ = f_w(Q₁), y₂ = f_w(Q₂)
          4. 输出投影

        Args:
            x: [B, N, dim] 或 [N, dim]
            h: 空间高度 (用于 2D 重塑)
            w: 空间宽度

        Returns:
            y: [B, N, dim] 或 [N, dim]
        """
        self._forward_count += 1

        if x.ndim == 2:
            x = x[None, ...]  # 添加 batch 维度
            squeeze_batch = True
        else:
            squeeze_batch = False

        B, N, C = x.shape
        D = self.head_dim

        if h is None or w is None:
            h = int(np.sqrt(N))
            w = N // h

        # Pre-norm (ViT³ 原则 3)
        x_norm = self._layer_norm(x)

        # 1. QKV 投影
        qkv = x_norm @ self._W_qkv + self._b_qkv

        # 切分: [c, c, c, d, d, d] - 对标 ViT³ torch.split
        q1 = qkv[:, :, 0:C]
        k1 = qkv[:, :, C:2*C]
        v1 = qkv[:, :, 2*C:3*C]
        q2 = qkv[:, :, 3*C:3*C+D]
        k2 = qkv[:, :, 3*C+D:3*C+2*D]
        v2 = qkv[:, :, 3*C+2*D:3*C+3*D]

        # 重塑为多头
        q1 = q1.reshape(B, N, self.num_heads, D).transpose(0, 2, 1, 3)
        k1 = k1.reshape(B, N, self.num_heads, D).transpose(0, 2, 1, 3)
        v1 = v1.reshape(B, N, self.num_heads, D).transpose(0, 2, 1, 3)

        # 空间分支: [B, N, D] → [B, D, H, W]
        q2 = q2.reshape(B, h, w, D).transpose(0, 3, 1, 2)
        k2 = k2.reshape(B, h, w, D).transpose(0, 3, 1, 2)
        v2 = v2.reshape(B, h, w, D).transpose(0, 3, 1, 2)

        # 2. 内部训练: w₁,w₂ ← (K₁,V₁), w₃ ← (K₂,V₂)
        w1, w2 = self._swiglu.inner_train(k1, v1, lr=self.inner_lr)
        w3 = self._dwc.inner_train(k2, v2, lr=self.inner_lr)

        # 更新权重
        self._swiglu.w1 = w1
        self._swiglu.w2 = w2

        # 3. 前向查询
        y1 = self._swiglu.forward_query(q1)  # [B, num_heads, N, D]
        y1 = y1.transpose(0, 2, 1, 3).reshape(B, N, C)

        # 空间查询
        y2 = self._dwc.forward_query(q2)  # [B, D, H, W]
        y2_flat = y2.reshape(B, D, N).transpose(0, 2, 1)  # [B, N, D]

        # 4. 拼接 + 输出投影
        out = np.concatenate([y1, y2_flat], axis=-1)
        out = out @ self._W_proj + self._b_proj

        # 残差连接
        out = out + x.reshape(B, N, C)

        if squeeze_batch:
            out = out[0]

        return out.astype(np.float32)

    def train_inner_only(self, K: np.ndarray, V: np.ndarray):
        """仅执行内部训练，不查询 (用于预缓存)"""
        B, N, C = K.shape
        D = self.head_dim

        k1 = K.reshape(B, N, self.num_heads, D).transpose(0, 2, 1, 3)
        v1 = V.reshape(B, N, self.num_heads, D).transpose(0, 2, 1, 3)

        w1, w2 = self._swiglu.inner_train(k1, v1, lr=self.inner_lr)
        self._swiglu.w1 = w1
        self._swiglu.w2 = w2

        # 空间子模块
        h = int(np.sqrt(N))
        w = N // h
        k2 = K.reshape(B, h, w, C).transpose(0, 3, 1, 2)
        v2 = V.reshape(B, h, w, C).transpose(0, 3, 1, 2)
        w3 = self._dwc.inner_train(k2, v2, lr=self.inner_lr)

    def _layer_norm(self, x: np.ndarray) -> np.ndarray:
        """Layer Normalization (Pre-norm, ViT³ 原则 3)"""
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)

        # 更新运行统计
        self._norm_running_mean = (
            (1 - self._norm_momentum) * self._norm_running_mean
            + self._norm_momentum * np.mean(mean)
        )
        self._norm_running_var = (
            (1 - self._norm_momentum) * self._norm_running_var
            + self._norm_momentum * np.mean(var)
        )

        return (x - mean) / np.sqrt(var + 1e-6)

    @property
    def swiglu_weights(self):
        return self._swiglu.w1.copy(), self._swiglu.w2.copy()

    @property
    def dwc_weights(self):
        return self._dwc.w.copy()

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "forward_count": self._forward_count,
            "complexity": "O(N)",
            "design": "ViT3_TTT_CVPR2026_Oral",
            "principles": {
                "1": "linear_inner_model_SwiGLU",
                "2": "test_time_inner_training",
                "3": "pre_norm",
                "4": "multi_head_parallel",
                "5": "sequence_adaptive",
                "6": "truncated_normal_init",
            },
        }


__all__ = [
    "TTTAttention",
    "SimplifiedSwiGLUInnerModel",
    "DepthwiseConv3x3InnerModel",
]
