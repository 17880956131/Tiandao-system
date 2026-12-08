# -*- coding: utf-8 -*-
"""
PE-Field 3D 位置编码场 — 对标 ICLR 2026 PE-Field 论文
========================================================

对标 MTLab/PE-Field (ICLR 2026):

  核心发现:
    "DiT 的 patch tokens 呈现惊人的独立性，
     即使扰动 PE，模型仍输出全局一致的图像。
     空间一致性主要由位置编码决定。"

  核心创新:
    "将位置编码从 2D 平面扩展到结构化 3D 场:
     1. 深度感知编码 (depth-aware) — 体积推理
     2. 层次化编码 (hierarchical) — 细粒度子 patch 控制
     3. 球坐标映射 (spherical) — (θ, φ, r) 视角控制"

  编码维度分解:
    2D 空间 PE (x, y)  → sin/cos( freq_x * x + freq_y * y )
    深度感知 PE (depth) → depth_bins 分层编码
    层次 PE   (scale)   → multi-scale sub-patch 梯度
    球坐标 PE (θ, φ, r) → 视角相关的球面谐波

  Tiandao NumPy 实现:
    - 兼容 TTT PatchEmbed (1 + num_patches, dim) 接口
    - 深度估计器联动 (DepthEstimator)
    - 球坐标视角控制 (phi/theta → PE 场调制)

  对标 PE-Field Fig.2 的几何理解:
    "PE 不仅编码位置，更编码几何结构和深度层次"

用法:
  pe_field = PEField3DEncoder(dim=384, depth_bins=16, num_scales=3)
  pe_3d = pe_field.encode(h=14, w=14, depth_map=estimated_depth)
  pe_view = pe_field.encode_view(phi=-5, theta=5, distance=1.0)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  PE-Field 3D 编码器
# ═══════════════════════════════════════════════

class PEField3DEncoder(BaseModule):
    """3D 位置编码场 — 对标 PE-Field 核心模块

    将 2D patch 位置编码扩展为三维:
      (x, y) → (x, y, depth, scale)

    编码策略:
      1. 2D 正弦 PE:  为 (h, w) 每个 patch 生成标准 2D 正弦编码
      2. 深度感知 PE:  根据 depth_map 调制编码幅值/相位
      3. 层次化 PE:    多尺度 sub-patch 编码 (coarse→fine)
      4. 球坐标 PE:    (θ, φ, r) → 视角相关的编码偏置

    对标 PE-Field 的 "depth-aware encodings for volumetric reasoning"
    """

    def __init__(self, dim: int = 384, depth_bins: int = 16,
                  num_scales: int = 3, temperature: float = 10000.0,
                  depth_range: Tuple[float, float] = (0.1, 10.0)):
        """
        Args:
            dim: 总编码维度 (必须能被 4 整除)
            depth_bins: 深度分层数
            num_scales: 层次化尺度数 (coarse/medium/fine)
            temperature: 频率基数
            depth_range: 深度范围 (min, max)
        """
        self.dim = dim
        self.depth_bins = depth_bins
        self.num_scales = num_scales
        self.temperature = temperature
        self.depth_range = depth_range

        # 维度分配: 2D空间 | 深度 | 层次 | 球面
        self.dim_2d = dim * 4 // 8       # 50% → 2D 空间
        self.dim_depth = dim * 2 // 8     # 25% → 深度感知
        self.dim_hier = dim // 8          # 12.5% → 层次化
        self.dim_spher = dim - self.dim_2d - self.dim_depth - self.dim_hier  # 12.5% → 球面

        # 2D 频率表
        freq = 1.0 / (
            self.temperature ** (np.arange(0, self.dim_2d // 2, 1) / (self.dim_2d // 2))
        )
        self._freq_2d = freq.astype(np.float32)

        # 深度 bin 中心
        self._depth_centers = np.linspace(
            depth_range[0], depth_range[1], depth_bins
        ).astype(np.float32)

        # 层次化尺度因子
        self._scale_factors = np.array(
            [2.0 ** s for s in range(num_scales)]
        ).astype(np.float32)

        # 球面谐波系数 (简化为方向向量分解)
        self._spher_dirs = self._build_sphere_directions()

        self._encode_count = 0

    def encode(self, h: int, w: int,
                depth_map: np.ndarray = None,
                cls_token: bool = True) -> np.ndarray:
        """生成完整的 PE-Field 3D 位置编码

        对标 PE-Field 的 "structured 3D field"

        Args:
            h: patch grid 高度
            w: patch grid 宽度
            depth_map: (h, w) 深度图, None = 均匀深度
            cls_token: 是否为 CLS token 预留位置

        Returns:
            pos_embed: (1+N_patches, dim) 或 (N_patches, dim)
        """
        self._encode_count += 1

        N = h * w

        # 1. 2D 空间 PE
        pe_2d = self._build_2d_pe(h, w)   # (N, dim_2d)

        # 2. 深度感知 PE
        if depth_map is not None:
            depth_down = self._resize_depth(depth_map, h, w)
            pe_depth = self._build_depth_pe(depth_down)  # (N, dim_depth)
        else:
            pe_depth = np.zeros((N, self.dim_depth), dtype=np.float32)

        # 3. 层次化 PE
        pe_hier = self._build_hierarchical_pe(h, w)  # (N, dim_hier)

        # 4. 球坐标 PE (默认: 正对视角)
        pe_spher = np.zeros((N, self.dim_spher), dtype=np.float32)

        # 拼接
        pe_full = np.concatenate([pe_2d, pe_depth, pe_hier, pe_spher], axis=1)

        # CLS token 的 PE (零向量或平均)
        if cls_token:
            cls_pe = np.zeros((1, self.dim), dtype=np.float32)
            pe_full = np.concatenate([cls_pe, pe_full], axis=0)

        return pe_full.astype(np.float32)

    def encode_view(self, phi: float = 0.0, theta: float = 0.0,
                     distance: float = 1.0,
                     h: int = 14, w: int = 14) -> np.ndarray:
        """视角相关的 PE-Field — 对标 PE-Field 的 phi/theta 控制

        通过球坐标调制位置编码来模拟视角变化。

        Args:
            phi: 方位角 (度)
            theta: 仰角 (度)
            distance: 视距
            h, w: patch grid 尺寸

        Returns:
            视角调制的 pos_embed
        """
        # 球坐标 → 3D 方向
        phi_rad = np.deg2rad(phi)
        theta_rad = np.deg2rad(theta)

        view_dir = np.array([
            np.cos(theta_rad) * np.cos(phi_rad),
            np.cos(theta_rad) * np.sin(phi_rad),
            np.sin(theta_rad),
        ], dtype=np.float32)

        # 基础 PE
        base_pe = self.encode(h, w, cls_token=False)

        # 视角调制: 每个 patch 的 PE 旋转/缩放
        view_pe = self._modulate_by_view(base_pe, view_dir, distance, h, w)

        # CLS token
        cls_pe = np.zeros((1, self.dim), dtype=np.float32)
        return np.concatenate([cls_pe, view_pe], axis=0).astype(np.float32)

    def encode_coord(self, x: float, y: float,
                      depth: float = 1.0,
                      scale: int = 1) -> np.ndarray:
        """单点坐标的 PE-Field — 对标 PE-Field 细粒度控制

        Args:
            x, y: 归一化坐标 [0, 1]
            depth: 深度值
            scale: 层次化尺度 (0=coarse, 1=medium, 2=fine)

        Returns:
            (dim,) 编码向量
        """
        # 2D PE
        pe_2d = np.zeros(self.dim_2d, dtype=np.float32)
        half = self.dim_2d // 4
        for i in range(half):
            freqs = self._freq_2d[i]
            pe_2d[2 * i] = np.sin(freqs * x * np.pi * 2)
            pe_2d[2 * i + 1] = np.cos(freqs * y * np.pi * 2)

        # 深度 PE
        pe_depth = self._encode_depth_bin(depth)

        # 层次 PE
        pe_hier = np.zeros(self.dim_hier, dtype=np.float32)
        if 0 <= scale < self.num_scales:
            sf = self._scale_factors[scale]
            for i in range(min(self.dim_hier // 2, 8)):
                pe_hier[2 * i] = np.sin(sf * (i + 1) * np.pi / 8)
                pe_hier[2 * i + 1] = np.cos(sf * (i + 1) * np.pi / 8)

        pe_spher = np.zeros(self.dim_spher, dtype=np.float32)

        return np.concatenate([pe_2d, pe_depth, pe_hier, pe_spher]).astype(np.float32)

    # ═══════════════════════════════════════════
    #  编码构建方法
    # ═══════════════════════════════════════════

    def _build_2d_pe(self, h: int, w: int) -> np.ndarray:
        """2D 正弦 PE — 对标标准 ViT PE 但扩展到 3D 兼容"""
        N = h * w
        pe = np.zeros((N, self.dim_2d), dtype=np.float32)
        half = self.dim_2d // 4

        for i in range(h):
            for j in range(w):
                idx = i * w + j
                for k in range(half):
                    freq = self._freq_2d[k]
                    pe[idx, 4 * k] = np.sin(freq * i)
                    pe[idx, 4 * k + 1] = np.cos(freq * j)
                    pe[idx, 4 * k + 2] = np.sin(freq * (i + j) * 0.5)
                    pe[idx, 4 * k + 3] = np.cos(freq * (i - j) * 0.5)

        return pe

    def _build_depth_pe(self, depth_map: np.ndarray) -> np.ndarray:
        """深度感知 PE — 对标 PE-Field depth-aware encoding"""
        N = depth_map.size
        pe = np.zeros((N, self.dim_depth), dtype=np.float32)

        flat_depth = depth_map.ravel()

        # 深度 bin 软编码 (对每个 bin 中心的高斯响应)
        for n in range(N):
            d = flat_depth[n]
            for b in range(self.depth_bins):
                dc = self._depth_centers[b]
                response = np.exp(-((d - dc) ** 2) / (2.0 * 0.5 ** 2))

                # 将响应编码到多个 PE 维度
                dim_per_bin = self.dim_depth // self.depth_bins
                if dim_per_bin >= 2:
                    start = b * dim_per_bin
                    pe[n, start] = response * np.sin(dc)
                    pe[n, start + 1] = response * np.cos(dc)

        return pe

    def _build_hierarchical_pe(self, h: int, w: int) -> np.ndarray:
        """层次化多尺度 PE — 对标 PE-Field hierarchical encoding"""
        N = h * w
        pe = np.zeros((N, self.dim_hier), dtype=np.float32)

        for s in range(self.num_scales):
            sf = self._scale_factors[s]
            scale_h = max(1, h // int(sf))
            scale_w = max(1, w // int(sf))

            dim_per_scale = self.dim_hier // self.num_scales
            start_dim = s * dim_per_scale

            for i in range(h):
                for j in range(w):
                    idx = i * w + j
                    ci = int(i / max(1, h / scale_h))  # coarse coord
                    cj = int(j / max(1, w / scale_w))

                    for k in range(min(dim_per_scale // 2, 4)):
                        f = (k + 1) * 2.0
                        pe[idx, start_dim + 2 * k] = np.sin(f * ci / max(scale_h, 1))
                        pe[idx, start_dim + 2 * k + 1] = np.cos(f * cj / max(scale_w, 1))

        return pe

    def _encode_depth_bin(self, depth: float) -> np.ndarray:
        """单深度值的 bin 编码"""
        pe = np.zeros(self.dim_depth, dtype=np.float32)
        for b in range(self.depth_bins):
            dc = self._depth_centers[b]
            response = np.exp(-((depth - dc) ** 2) / 0.5)
            dim_per_bin = self.dim_depth // self.depth_bins
            if dim_per_bin >= 2:
                pe[b * dim_per_bin] = response * np.sin(dc)
                pe[b * dim_per_bin + 1] = response * np.cos(dc)
        return pe

    def _modulate_by_view(self, pe: np.ndarray, view_dir: np.ndarray,
                            distance: float, h: int, w: int) -> np.ndarray:
        """视角相关的 PE 调制 — 对标 PE-Field 视角控制

        原理: 视角变化 → 每个 patch 的可见性/几何关系变化 → PE 调制
        """
        N = h * w
        view_pe = pe.copy()

        for i in range(h):
            for j in range(w):
                idx = i * w + j
                # patch 中心的归一化位置
                px = (j + 0.5) / w
                py = (i + 0.5) / h

                # 从视角方向计算的投影系数
                dot_xy = view_dir[0] * px + view_dir[1] * py
                depth_factor = 1.0 / max(view_dir[2] * distance, 0.1)

                # 调制 2D 部分
                mod_2d = np.tanh(dot_xy * np.pi) * depth_factor
                view_pe[idx, :self.dim_2d] *= (1.0 + 0.3 * mod_2d)

                # 调制深度部分
                view_pe[idx, self.dim_2d:self.dim_2d + self.dim_depth] *= depth_factor

        return view_pe

    def _resize_depth(self, depth_map: np.ndarray,
                       h: int, w: int) -> np.ndarray:
        """将深度图调整到 patch grid 尺寸"""
        if depth_map.shape[:2] == (h, w):
            return depth_map

        # 简单平均池化
        dh, dw = depth_map.shape[:2]
        out = np.zeros((h, w), dtype=np.float32)
        pyr_h = int(np.ceil(dh / h))
        pyr_w = int(np.ceil(dw / w))

        for i in range(h):
            for j in range(w):
                r0 = i * pyr_h
                r1 = min((i + 1) * pyr_h, dh)
                c0 = j * pyr_w
                c1 = min((j + 1) * pyr_w, dw)
                patch = depth_map[r0:r1, c0:c1]
                out[i, j] = np.mean(patch) if patch.size > 0 else 1.0

        return out

    def _build_sphere_directions(self) -> np.ndarray:
        """预构建球面方向向量"""
        n = min(16, self.dim_spher // 3)
        dirs = np.zeros((n, 3), dtype=np.float32)
        for k in range(n):
            th = np.pi * k / n
            ph = 2 * np.pi * k / n
            dirs[k] = [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
        return dirs

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "dim_2d": self.dim_2d, "dim_depth": self.dim_depth,
            "dim_hier": self.dim_hier, "dim_spher": self.dim_spher,
            "depth_bins": self.depth_bins, "num_scales": self.num_scales,
            "encode_count": self._encode_count,
        }


__all__ = ["PEField3DEncoder"]
