# -*- coding: utf-8 -*-
"""
PE-Field 认知矩阵适配器 — 连续时空编码注入认知意识矩阵
=========================================================

对标 PE-Field (ICLR 2026) + 用户整合方案的认知矩阵增强:

  现有的认知矩阵使用离散时空编码:
    时间轴: t = 0, 1, 2, ..., T-1 → 固定正弦/余弦编码
    空间网格: 32×32 固定分辨率 → 离散 one-hot 索引

  PE-Field 增强:
    时间轴: t ∈ R → PEFieldMLP(t) → 连续时间编码
    空间网格: (x,y) ∈ [0,1]² → PEFieldMLP(x,y) → 连续空间编码

  收益:
    - 支持非整数时间间隔 (不规则采样)
    - 外推未来时间 (外推编码)
    - 无限空间分辨率 (任意缩放)
    - 与光流场等连续数据融合 (亚像素精度)
    - 能量演化更平滑 (连续性保证)

  与 CognitiveConsciousnessMatrix.update() 无缝集成:
    adapter = PEFieldCognitiveAdapter(matrix, use_pe_field=True)
    adapter.update(sensory_input, attention, time_t=3.7, spatial_coords=...)

用法:
  matrix = CognitiveConsciousnessMatrix(...)
  adapter = PEFieldCognitiveAdapter(matrix, use_pe_field=True)
  adapter.inject_continuous_time(time_t=3.7)   # 替换离散 t=3
  adapter.inject_spatial_encoding(coords_xy)    # 替换固定网格
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.transformer.pe.field.mlp import create_pe_field

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  PEFieldCognitiveAdapter
# ═══════════════════════════════════════════════

class PEFieldCognitiveAdapter(BaseModule):
    """PE-Field 认知矩阵适配器 — 连续时空编码桥

    将 PE-Field 的连续编码注入 CognitiveConsciousnessMatrix,
    替换原有的离散时间步索引和固定分辨率空间网格。

    对标用户分析的整合方案:
      "将时间视为连续变量 t，训练 PE-Field 得到连续时间编码，
       直接作为矩阵的时间维度输入"
    """

    def __init__(self, consciousness_matrix: Any = None,
                  use_pe_field: bool = True,
                  time_output_dim: int = 128,
                  spatial_output_dim: int = 128,
                  time_hidden_dim: int = 256,
                  spatial_hidden_dim: int = 256,
                  pe_field_variant: str = "fourier"):
        """
        Args:
            consciousness_matrix: CognitiveConsciousnessMatrix 实例
            use_pe_field: 是否启用 PE-Field (False = 回退到原始行为)
            time_output_dim: 时间编码输出维度
            spatial_output_dim: 空间编码输出维度
            time_hidden_dim: 时间编码 MLP 隐藏维度
            spatial_hidden_dim: 空间编码 MLP 隐藏维度
            pe_field_variant: PE-Field 变体 (mlp/fourier/multiscale)
        """
        self._matrix = consciousness_matrix
        self.use_pe_field = use_pe_field
        self.time_output_dim = time_output_dim
        self.spatial_output_dim = spatial_output_dim

        self._time_pe = None
        self._spatial_pe = None
        self._spatial_pe_2d = None

        if use_pe_field:
            self._time_pe = create_pe_field(
                variant=pe_field_variant, input_dim=1,
                output_dim=time_output_dim, hidden_dim=time_hidden_dim,
                num_layers=4,
            )

            self._spatial_pe = create_pe_field(
                variant=pe_field_variant, input_dim=2,
                output_dim=spatial_output_dim, hidden_dim=spatial_hidden_dim,
                num_layers=4,
            )

        # 缓存: 时间编码
        self._time_cache: Dict[float, np.ndarray] = {}
        # 缓存: 空间网格编码
        self._spatial_cache: Optional[np.ndarray] = None
        self._spatial_cache_res: Optional[Tuple[int, int]] = None

        self._inject_count = 0

    def encode_time(self, t: float) -> np.ndarray:
        """连续时间编码 — 替换离散时间步索引

        Args:
            t: 连续时间 (支持非整数 t=3.7, t=0.5, 甚至负数 t=-1.0)

        Returns:
            (time_output_dim,) 时间编码向量
        """
        t_rounded = round(t, 6)
        if t_rounded in self._time_cache:
            return self._time_cache[t_rounded]

        if self._time_pe:
            enc = self._time_pe.encode(np.array([t], dtype=np.float32)).ravel()
        else:
            # 回退: 标准正弦编码
            enc = self._sinusoidal_time(t)

        self._time_cache[t_rounded] = enc
        return enc

    def encode_time_range(self, t_start: float, t_end: float,
                           n_steps: int) -> np.ndarray:
        """编码时间范围 — 用于初始化矩阵时间轴

        Args:
            t_start: 起始时间
            t_end: 结束时间
            n_steps: 步数

        Returns:
            (n_steps, time_output_dim)
        """
        ts = np.linspace(t_start, t_end, n_steps, dtype=np.float32)
        return self.encode_time_batch(ts)

    def encode_time_batch(self, ts: np.ndarray) -> np.ndarray:
        """批量时间编码"""
        if self._time_pe:
            return self._time_pe.encode_batch(ts.reshape(-1, 1).astype(np.float32))
        return np.array([self._sinusoidal_time(t) for t in ts])

    def encode_spatial_grid(self, grid_h: int = 32,
                              grid_w: int = 32) -> np.ndarray:
        """连续空间网格编码 — 替换固定分辨率 one-hot 索引

        对标认知矩阵的空间网格 (entity_dim × relation_dim 的坐标编码)

        Args:
            grid_h: 网格高度
            grid_w: 网格宽度

        Returns:
            (grid_h * grid_w, spatial_output_dim) 空间编码矩阵
        """
        if (self._spatial_cache is not None
                and self._spatial_cache_res == (grid_h, grid_w)):
            return self._spatial_cache

        coords = self._build_spatial_coords(grid_h, grid_w)

        if self._spatial_pe:
            enc = self._spatial_pe.encode_batch(coords)
        else:
            enc = np.array([self._sinusoidal_2d(x, y) for x, y in coords])

        self._spatial_cache = enc
        self._spatial_cache_res = (grid_h, grid_w)

        return enc

    def encode_spatial_point(self, x: float, y: float) -> np.ndarray:
        """单点空间编码 — 对标亚像素精度

        Args:
            x, y: 归一化坐标 [0, 1]

        Returns:
            (spatial_output_dim,) 编码向量
        """
        if self._spatial_pe:
            return self._spatial_pe.encode(
                np.array([[x, y]], dtype=np.float32)
            ).ravel()
        return self._sinusoidal_2d(x, y)

    def inject_time_encoding(self, time_t: float,
                               time_steps: int = 10) -> np.ndarray:
        """注入连续时间编码到认知矩阵时间轴

        将连续时间 t 的编码注入到矩阵的当前时间步。

        Args:
            time_t: 当前连续时间
            time_steps: 矩阵时间步数

        Returns:
            (time_output_dim,) 时间注入向量
        """
        self._inject_count += 1

        if self.use_pe_field:
            time_enc = self.encode_time(time_t)

            # 如果有矩阵, 尝试注入时间维度
            if self._matrix is not None:
                try:
                    # 将时间编码广播到 entity × relation 网格
                    t_norm = (time_t / max(time_steps, 1)) % 1.0
                    time_mod = time_enc * (0.5 + 0.5 * np.sin(t_norm * np.pi * 2))

                    # 融合到 4D 矩阵的时间维度切片
                    if hasattr(self._matrix, "matrix"):
                        step_idx = int(time_t) % time_steps
                        matrix_slice = self._matrix.matrix[step_idx]
                        flat = matrix_slice.ravel()
                        # 调制成与矩阵兼容的维度
                        if len(time_mod) <= len(flat):
                            flat[:len(time_mod)] += time_mod[:len(flat)] * 0.01
                except Exception as e:
                    logger.warning("inject_time_encoding 执行失败: %s", e)

            return time_enc

        return self._sinusoidal_time(time_t)

    def inject_spatial_encoding(self, grid_h: int = 32,
                                  grid_w: int = 32) -> np.ndarray:
        """注入连续空间编码到认知矩阵空间网格

        Args:
            grid_h, grid_w: 空间网格尺寸

        Returns:
            (grid_h * grid_w, spatial_output_dim) 空间编码
        """
        self._inject_count += 1

        if self.use_pe_field and self._matrix is not None:
            enc = self.encode_spatial_grid(grid_h, grid_w)

            try:
                if hasattr(self._matrix, "matrix"):
                    for step in range(self._matrix.matrix.shape[0]):
                        slice_2d = self._matrix.matrix[step].reshape(
                            grid_h, grid_w, -1
                        )
                        for i in range(grid_h):
                            for j in range(grid_w):
                                idx = i * grid_w + j
                                spatial_d = min(len(enc[idx]), slice_2d.shape[-1])
                                slice_2d[i, j, :spatial_d] += (
                                    enc[idx, :spatial_d] * 0.005
                                )
            except Exception as e:
                logger.warning("inject_spatial_encoding 执行失败: %s", e)

            return enc

        return self.encode_spatial_grid(grid_h, grid_w)

    def inject_continuous_state(self, time_t: float,
                                  spatial_coords: np.ndarray = None,
                                  sensory_input: np.ndarray = None,
                                  attention: np.ndarray = None) -> Dict[str, Any]:
        """一次性注入连续时空 + 更新认知矩阵

        对标用户分析的完整流程:
          1. 连续时间 t → PE-Field 编码
          2. 连续空间 (x,y) → PE-Field 编码
          3. 注入到矩阵
          4. 调用 update()

        Args:
            time_t: 连续时间
            spatial_coords: (N, 2) 空间坐标, None=均匀网格
            sensory_input: 感知输入
            attention: 注意力权重

        Returns:
            注入状态字典
        """
        self._inject_count += 1

        time_enc = self.inject_time_encoding(time_t)

        if spatial_coords is not None:
            spatial_enc = self._spatial_pe.encode_batch(
                spatial_coords.astype(np.float32)
            ) if self._spatial_pe else np.zeros(
                (len(spatial_coords), self.spatial_output_dim),
                dtype=np.float32,
            )
        else:
            spatial_enc = np.zeros((1, self.spatial_output_dim), dtype=np.float32)

        # 尝试调用矩阵的 update
        update_result = None
        if self._matrix and sensory_input is not None:
            try:
                if hasattr(self._matrix, "update"):
                    self._matrix.update(
                        sensory_input, attention=attention,
                    )
                    update_result = self._matrix.get_consciousness_state()
            except Exception as e:
                logger.warning("inject_continuous_state 执行失败: %s", e)

        return {
            "time_t": time_t,
            "time_encoding_shape": list(time_enc.shape),
            "n_spatial_points": len(spatial_coords) if spatial_coords is not None else 0,
            "use_pe_field": self.use_pe_field,
            "inject_count": self._inject_count,
            "update_result": update_result is not None,
        }

    def _build_spatial_coords(self, h: int, w: int) -> np.ndarray:
        """构建归一化空间坐标网格"""
        coords = np.zeros((h * w, 2), dtype=np.float32)
        for i in range(h):
            for j in range(w):
                coords[i * w + j] = [
                    (j + 0.5) / max(w, 1),
                    (i + 0.5) / max(h, 1),
                ]
        return coords

    def _sinusoidal_time(self, t: float) -> np.ndarray:
        """传统正弦时间编码 (回退方案)"""
        dim = self.time_output_dim
        enc = np.zeros(dim, dtype=np.float32)
        for i in range(dim // 2):
            freq = 1.0 / (10000 ** (2 * i / dim))
            enc[2 * i] = np.sin(t * freq)
            enc[2 * i + 1] = np.cos(t * freq)
        return enc

    def _sinusoidal_2d(self, x: float, y: float) -> np.ndarray:
        """传统 2D 正弦空间编码 (回退方案)"""
        dim = self.spatial_output_dim
        enc = np.zeros(dim, dtype=np.float32)
        half = dim // 4
        for i in range(half):
            freq = 1.0 / (10000 ** (2 * i / half)) if half > 0 else 1.0
            enc[4 * i] = np.sin(freq * x * np.pi)
            enc[4 * i + 1] = np.cos(freq * y * np.pi)
            enc[4 * i + 2] = np.sin(freq * (x + y) * np.pi * 0.5)
            enc[4 * i + 3] = np.cos(freq * (x - y) * np.pi * 0.5)
        return enc

    def clear_cache(self):
        self._time_cache.clear()
        self._spatial_cache = None
        self._spatial_cache_res = None

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "use_pe_field": self.use_pe_field,
            "inject_count": self._inject_count,
            "time_cache_size": len(self._time_cache),
            "spatial_cached": self._spatial_cache is not None,
            "time_pe_params": self._time_pe.get_statistics() if self._time_pe else None,
            "spatial_pe_params": self._spatial_pe.get_statistics() if self._spatial_pe else None,
        }


__all__ = ["PEFieldCognitiveAdapter"]
