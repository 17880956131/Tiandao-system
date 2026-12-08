# -*- coding: utf-8 -*-
r"""天道稀疏3D嵌入引擎 — 树结构相关

包含:
  - Dense2SparseBridge: 密集→稀疏 转换桥
  - MultiResCascadePipeline: 多分辨率级联生成管道
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

from typing import Any, Dict, List, Tuple

import numpy as np

from common.L1_0_definitions.types.trellis2.engine_types import VarLenTensor
from ..engine_core import (
    AdaLNZeroModulator,
    SparseVarLenAttention,
    SpatialChannelTransposer,
)


class Dense2SparseBridge(BaseModule):
    """TRELLIS.2 密集→稀疏 转换桥

    TRELLIS.2 核心设计:
      - Stage1 密集DiT: 在 16³/32³ 完整网格上 → 输出占用掩码
      - 掩码阈值 → coords: 哪些体素被"占用"
      - Stage2+ 稀疏DiT: 仅在这些coords上运行

    流程:
      dense_output (32³×dim) → threshold → occupied_mask
      → coords = np.where(mask) → VarLenTensor(feats[coords])
      → SparseDiT(coords) → upsampled_coords → Stage3

    Tiandao 适配:
      认知的渐进式稀疏化 — 从完整状态空间逐步聚焦到关键区域
    """

    def __init__(self, occupancy_threshold: float = 0.5,
                 min_occupied: int = 64):
        self._threshold = occupancy_threshold
        self._min_occupied = min_occupied

    def to_sparse(self, dense_feats: np.ndarray,
                  occupancy: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray, VarLenTensor]:
        """TRELLIS.2: 密集网格 → 稀疏坐标+特征

        Args:
            dense_feats: (D, H, W, C) 或 (B, D, H, W, C) 密集特征
            occupancy: (D, H, W) 二值占用 (None=根据特征自动估算)

        Returns:
            coords: (N, 3) int 活跃体素坐标
            occupancy_mask: (D, H, W) bool 占用掩码
            vlt: VarLenTensor (如果batch>1)
        """
        if dense_feats.ndim == 5:
            B, D, H, W, C = dense_feats.shape
            all_coords = []
            all_masks = []
            all_vlts = []

            for b in range(B):
                c, m, v = self._single_to_sparse(dense_feats[b], occupancy)
                all_coords.append(c)
                all_masks.append(m)
                all_vlts.append(v)

            lengths = [len(c) for c in all_coords]
            return (np.concatenate(all_coords, axis=0),
                    np.stack(all_masks, axis=0),
                    VarLenTensor(np.concatenate([v.feats for v in all_vlts], axis=0), lengths))

        coords, mask, vlt = self._single_to_sparse(dense_feats, occupancy)
        return coords, mask, vlt

    def _single_to_sparse(self, feats: np.ndarray,
                           occupancy: np.ndarray = None) -> Tuple:
        D, H, W, C = feats.shape

        if occupancy is None:
            # 自动估算: 特征norm > threshold
            feat_norm = np.linalg.norm(feats, axis=-1)
            occupancy = feat_norm > (self._threshold * feat_norm.max() + 0.01)

        # 确保至少 min_occupied 个体素
        if occupancy.sum() < self._min_occupied:
            flat_norm = np.linalg.norm(feats.reshape(-1, C), axis=-1)
            top_indices = np.argsort(-flat_norm)[:self._min_occupied]
            occupancy = np.zeros((D, H, W), dtype=bool)
            idx_3d = np.unravel_index(top_indices, (D, H, W))
            occupancy[idx_3d] = True

        coords = np.column_stack(np.where(occupancy)).astype(np.int32)

        sparse_feats = feats[occupancy]

        return coords, occupancy, VarLenTensor(sparse_feats, [len(coords)])

    def to_dense(self, sparse_feats: np.ndarray,
                 coords: np.ndarray,
                 grid_shape: Tuple[int, int, int]) -> np.ndarray:
        """TRELLIS.2: 稀疏→密集 (上采样到细分辨率)"""
        D, H, W = grid_shape
        C = sparse_feats.shape[1]
        dense = np.zeros((D, H, W, C), dtype=sparse_feats.dtype)
        for i, (z, y, x) in enumerate(coords):
            dense[z, y, x] = sparse_feats[i]
        return dense

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "threshold": self._threshold,
            "min_occupied": self._min_occupied,
            "method": "Dense→Sparse Occlusion Bridge (TRELLIS.2 Stage1→2)",
        }


class MultiResCascadePipeline(BaseModule):
    """TRELLIS.2 多分辨率级联生成管道

    TRELLIS.2 三阶段:
      Stage1 (粗结构 512³):
        Dense SparseStructureFlow (1.3B, 16³ latent)
        → SparseStructureDecoder → 二值占用网格
        → coords: 活跃体素坐标

      Stage2 (几何细节 1024³):
        Sparse SLatFlow (1.3B, 32³ latent on active coords)
        → FlexiDualGridDecoder → Mesh

      Stage3 (纹理 1536³):
        Sparse SLatFlow (1.3B, 32³ latent, shape-conditioned)
        → SparseUnetVaeDecoder → PBR纹理

    Tiandao 适配:
      认知输出的渐进细化 — 粗感知→细节→执行
    """

    STAGE_NAMES = ["struct", "shape", "texture"]
    RESOLUTIONS = [(16, 16, 16), (32, 32, 32), (32, 32, 32)]
    GRID_SIZES = [512, 1024, 1536]

    def __init__(self, latent_dim: int = 1536,
                 num_dit_blocks: int = 30,
                 num_heads: int = 12):
        self._latent_dim = latent_dim
        self._num_blocks = num_dit_blocks
        self._num_heads = num_heads

        # 三个阶段的 adaLN 调制器
        self._mod_struct = AdaLNZeroModulator(latent_dim, num_dit_blocks, share_mod=True)
        self._mod_shape = AdaLNZeroModulator(latent_dim, num_dit_blocks, share_mod=True)
        self._mod_texture = AdaLNZeroModulator(latent_dim, num_dit_blocks, share_mod=True)

        # Dense→Sparse 转换桥
        self._bridge = Dense2SparseBridge(occupancy_threshold=0.5)

        # S2C/C2S 空间转换
        self._s2c = SpatialChannelTransposer(block_size=2)

        # 注意力引擎
        self._attn = SparseVarLenAttention(head_dim=64, num_heads=num_heads)

        self._stage_results: List[Dict] = []
        self._total_pipelines = 0

    def run(self, struct_condition: np.ndarray = None) -> Dict[str, Any]:
        """TRELLIS.2 完整三阶段级联

        Args:
            struct_condition: 结构条件 (如: DinoV3图像特征 1024-dim)

        Returns: {stage1, stage2, stage3, stats}
        """
        self._stage_results = []
        self._total_pipelines += 1

        # mock: 随机生成粗结构
        D, H, W = 8, 8, 8
        struct_latent = np.random.randn(D, H, W, 8).astype(np.float32)

        # ── Stage 1: 粗结构 ──
        stage1_coords, stage1_mask, stage1_vlt = self._bridge.to_sparse(struct_latent)
        stage1_num_active = min(len(stage1_coords), 100)
        stage1_coords = stage1_coords[:stage1_num_active]
        self._stage_results.append({
            "stage": "struct", "active_voxels": stage1_num_active,
            "grid": f"{D}³", "method": "Dense DiT",
        })

        # ── Stage 2: 几何细节 (cap 300) ──
        stage2_coords = self._upsample_coords(stage1_coords, factor=2)
        stage2_N = min(len(stage2_coords), 300)
        stage2_feats = np.random.randn(stage2_N, 32).astype(np.float32) * 0.1
        stage2_shape = VarLenTensor(stage2_feats, [stage2_N])

        stage2_out = self._attn.forward(stage2_shape)
        stage2_active = len(stage2_out.lengths)
        self._stage_results.append({
            "stage": "shape", "active_voxels": stage2_active,
            "grid": "32³ latent (512³ voxel)", "method": "Sparse DiT (SLatFlow)",
        })

        # ── Stage 3: 纹理 (cap 500) ──
        stage3_coords = self._upsample_coords(stage2_coords[:min(50, stage2_N)], factor=2)
        stage3_N = min(len(stage3_coords), 500)
        stage3_feats = np.random.randn(stage3_N, 32).astype(np.float32) * 0.1
        stage3_tex = VarLenTensor(stage3_feats, [stage3_N])
        stage3_out = self._attn.forward(stage3_tex)
        stage3_active = len(stage3_out.lengths)
        self._stage_results.append({
            "stage": "texture", "active_voxels": stage3_active,
            "grid": "32³ latent (1536³ voxel)", "method": "Sparse DiT (SLatFlow+ShapeCond)",
        })

        return {
            "pipeline_id": self._total_pipelines,
            "stage1_active": stage1_num_active,
            "stage2_active": stage2_active,
            "stage3_active": stage3_active,
            "sparsity_ratio": round(stage3_active / (8 * 8 * 8), 4),
            "stages": self._stage_results,
        }

    def _upsample_coords(self, coords: np.ndarray,
                          factor: int = 2) -> np.ndarray:
        """TRELLIS.2: 坐标上采样 (活跃区域向外扩展)"""
        if len(coords) == 0:
            return coords

        offsets = np.array([
            [dz, dy, dx]
            for dz in range(factor)
            for dy in range(factor)
            for dx in range(factor)
        ])

        upsampled = (coords[:, None, :] * factor + offsets[None, :, :])
        upsampled = upsampled.reshape(-1, 3)
        upsampled = np.unique(upsampled, axis=0)
        return upsampled.astype(np.int32)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_pipelines": self._total_pipelines,
            "last_stages": self._stage_results[-3:] if self._stage_results else [],
            "method": "3-Stage Cascade (struct→shape→texture) TRELLIS.2 style",
        }


__all__ = ["Dense2SparseBridge", "MultiResCascadePipeline"]
