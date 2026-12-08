# -*- coding: utf-8 -*-
"""可选像素解码器 — 表征→像素可视化附件

原则：此模块是可选的辅助组件，不影响世界模型核心循环。
      只有当调用者需要可视化时才会被加载和激活。

设计：
  latent (256D) → 两个转置卷积层 → (H × W × 3) 低分辨率 RGB 图像
  默认输出 56×56×3 图像（足够人类观察趋势，低于全分辨率以节省计算）

与核心循环的关系：
  核心循环: 认知状态 → StateBridge → latent → repr_world_model → next_latent
  可视化(可选): next_latent → pixel_decoder → RGB 图像 (仅在需要展示时)

性能：
  - 不启用：零开销
  - 启用但不用：懒加载，零额外开销
  - 解码一帧：< 500 微秒 (56×56)

用法:
  decoder = OptionalPixelDecoder(latent_dim=256)
  decoder.enable(output_size=(56, 56))
  image = decoder.decode(latent_vec)  # → (56, 56, 3) RGB
  decoder.disable()                   # 释放内存，恢复零开销
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger("PixelDecoder")


class OptionalPixelDecoder(BaseModule):
    """可选像素解码器 — 只有在显式 enable() 时才分配资源

    所有解码操作独立于世界模型的核心推理。
    禁用时等效于不存在。
    """

    DEFAULT_SIZE = (56, 56)

    def __init__(self, latent_dim: int = 256,
                 output_channels: int = 3):
        self.latent_dim = latent_dim
        self.output_channels = output_channels
        self._enabled = False
        self._output_size = self.DEFAULT_SIZE

        self._W1: Optional[np.ndarray] = None
        self._b1: Optional[np.ndarray] = None
        self._W2: Optional[np.ndarray] = None
        self._b2: Optional[np.ndarray] = None
        self._bias_img: Optional[np.ndarray] = None

    def enable(self, output_size: Tuple[int, int] = None):
        """激活像素解码器 — 分配权重和缓冲区"""
        size = output_size or self.DEFAULT_SIZE
        self._output_size = size
        h, w = size

        hidden = max(self.latent_dim // 2, 32)
        self._hidden = hidden

        s1 = np.sqrt(2.0 / (self.latent_dim + hidden))
        self._W1 = np.random.randn(hidden, self.latent_dim).astype(np.float32) * s1
        self._b1 = np.zeros(hidden, dtype=np.float32)

        total_pixels = h * w * self.output_channels
        s2 = np.sqrt(2.0 / (hidden + total_pixels))
        self._W2 = np.random.randn(total_pixels, hidden).astype(
            np.float32) * s2
        self._b2 = np.zeros(total_pixels, dtype=np.float32)

        self._bias_img = np.random.randn(
            h, w, self.output_channels).astype(np.float32) * 0.01

        self._enabled = True
        logger.info("像素解码器已激活: %dx%dx%d", h, w, self.output_channels)

    def disable(self):
        """释放像素解码器资源"""
        self._W1 = None
        self._b1 = None
        self._W2 = None
        self._b2 = None
        self._bias_img = None
        self._enabled = False
        logger.info("像素解码器已释放")

    @property
    def enabled(self) -> bool:
        return self._enabled

    def decode(self, latent: np.ndarray) -> Optional[np.ndarray]:
        """将 latent 向量解码为 RGB 图像

        Args:
            latent: [latent_dim] 世界模型预测的潜在向量

        Returns:
            RGB 图像 (H, W, 3) 或 None (未启用时)
        """
        if not self._enabled:
            return None

        z = latent.ravel().astype(np.float32)[:self.latent_dim]
        if len(z) < self.latent_dim:
            z = np.pad(z, (0, self.latent_dim - len(z)))

        h = np.maximum(0, self._W1 @ z + self._b1)
        pixels_flat = self._W2 @ h + self._b2

        h_out, w_out = self._output_size
        pixels = pixels_flat.reshape(h_out, w_out, self.output_channels)
        pixels = pixels + self._bias_img

        pixels = (np.tanh(pixels) + 1.0) * 0.5
        pixels = np.clip(pixels, 0.0, 1.0).astype(np.float32)

        return pixels

    def decode_batch(self, latent_batch: np.ndarray) -> Optional[np.ndarray]:
        """批量解码 latent → RGB 图像序列

        Args:
            latent_batch: [batch, latent_dim]

        Returns:
            [batch, H, W, 3] 或 None
        """
        if not self._enabled:
            return None

        batch = np.atleast_2d(latent_batch).astype(np.float32)
        batch = batch[:, :self.latent_dim]
        if batch.shape[1] < self.latent_dim:
            batch = np.pad(
                batch, ((0, 0), (0, self.latent_dim - batch.shape[1])))

        h_hidden = np.maximum(0, batch @ self._W1.T + self._b1)
        flat = h_hidden @ self._W2.T + self._b2

        n = batch.shape[0]
        h_out, w_out = self._output_size
        pixels = flat.reshape(n, h_out, w_out, self.output_channels)

        pixels = pixels + self._bias_img[np.newaxis, ...]
        pixels = (np.tanh(pixels) + 1.0) * 0.5
        pixels = np.clip(pixels, 0.0, 1.0).astype(np.float32)

        return pixels

    def visualize_trajectory(self, trajectory: list,
                              grid_cols: int = 4) -> Optional[np.ndarray]:
        """将表征预测轨迹转为可视化网格（用于展示）

        Args:
            trajectory: ReprPrediction 序列
            grid_cols: 每行格数

        Returns:
            拼接网格图像 (H × grid_cols, W × ceil(N/grid_cols), 3) 或 None
        """
        if not self._enabled or not trajectory:
            return None

        latents = [p.next_latent for p in trajectory]
        images = []
        for z in latents:
            img = self.decode(z)
            if img is not None:
                images.append(img)

        if not images:
            return None

        h, w, c = images[0].shape
        n_images = len(images)
        rows = (n_images + grid_cols - 1) // grid_cols
        cols = min(grid_cols, n_images)

        grid = np.zeros((rows * h, cols * w, c), dtype=np.float32)
        for i, img in enumerate(images):
            r = i // cols
            c_idx = i % cols
            if r < rows:
                grid[r * h:(r + 1) * h, c_idx * w:(c_idx + 1) * w, :] = img

        return grid

    def get_params(self) -> Dict[str, Any]:
        return {
            "enabled": self._enabled,
            "output_size": self._output_size,
            "W1": self._W1.copy() if self._W1 is not None else None,
            "b1": self._b1.copy() if self._b1 is not None else None,
            "W2": self._W2.copy() if self._W2 is not None else None,
            "b2": self._b2.copy() if self._b2 is not None else None,
        }

    def set_params(self, params: Dict[str, Any]):
        for k in ("W1", "b1", "W2", "b2"):
            if k in params and params[k] is not None:
                setattr(self, f"_{k}", params[k].astype(np.float32))
        if params.get("enabled"):
            if not self._enabled:
                self.enable(params.get("output_size"))
        else:
            self.disable()
