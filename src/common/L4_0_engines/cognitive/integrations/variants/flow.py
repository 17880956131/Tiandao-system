# -*- coding: utf-8 -*-
"""
光流→空间网格→认知矩阵 三向桥接器

补全断开的管道:
  FlowGridEncoder       — 光流 (H,W,2)→4值编码 (x,y,u,v) → 空间网格注入
  SpatialCognitiveInject — 空间网格 → 认知矩阵 entity_dim 切片注入
  FlowCognitiveBridge    — 统一入口: 光流→网格→认知 一条链路

编码方案:
  光流每个像素 (u,v) → 4值空间特征:
    cell_x = x / cell_size     (归一化, 浮点, 0.0~1.0)
    cell_y = y / cell_size
    flow_u = u                  (亚像素精度保留)
    flow_v = v

  4值 → embed_dim 维 padding:
    前4维: [cell_x, cell_y, flow_u, flow_v]
    其余: 零填充

注入策略:
  光流网格 → 认知矩阵 entity_dim 切片:
    grid_cell(i,j) → entity_idx = (i*grid_w + j) % entity_dim
    → matrix[time_idx, entity_idx, :, :] *= (1 - α) + α * cell_embedding
    → 每个 grid cell 对应认知矩阵的一个 entity 维度切片

  bbox实体 → entity_idx:
    label_hash → entity_idx = hash(label) % entity_dim
    → matrix[time_idx, entity_idx, :, :] 写入实体嵌入

用法:
  bridge = FlowCognitiveBridge(entity_dim=64, grid_cells=16)
  bridge.inject_flow(flow_field, prev_frame, next_frame)
  bridge.inject_detections(detections, frame)
  spatial_state = bridge.to_cognitive_matrix(matrix)
"""
from __future__ import annotations
import warnings
warnings.warn(
    "This module is deprecated. Use common.L3_0_base.OmniCrossModalFusion instead.\n"
    "See foundation/omni_cross_modal.py for the unified cross-modal fusion API.",
    DeprecationWarning, stacklevel=2
)

from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("FlowGridBridge")


class FlowGridEncoder(BaseModule):
    """
    光流编码器 — (H,W,2) → 空间网格注入

    每像素存储 4 个值:
      cell_x, cell_y — 归一化网格坐标 (0.0~1.0)
      flow_u, flow_v — 运动向量 (亚像素精度保留)

    降采样策略:
      - 可分 block_avg 和 block_max 两种
      - block_avg: 色块内 u/v 均值 → 保留全局运动趋势
      - block_max: 色块内 max magnitude 坐标 → 保留运动边缘
      - hybrid(默认): block_avg 写入网格, block_max 额外写入边缘网格

    输出: Dict[Tuple[int,int], np.ndarray] → embed_dim 维向量
    """

    def __init__(self, embed_dim: int = 64, grid_cells: int = 16,
                 block_mode: str = "hybrid"):
        self.embed_dim = embed_dim
        self.grid_cells = grid_cells
        self.block_mode = block_mode

    def encode_flow(self, flow_field: np.ndarray,
                    frame_h: int, frame_w: int,
                    ) -> Dict[Tuple[int, int], np.ndarray]:
        """
        将稠密光流场 (H,W,2) 编码为空间网格嵌入

        Args:
          flow_field: (H,W,2) — u,v 运动向量
          frame_h, frame_w: 原图尺寸
        Returns:
          Dict[(grid_x, grid_y), embedding(embed_dim,)]
        """
        FH, FW = flow_field.shape[:2]
        block_h = FH / self.grid_cells
        block_w = FW / self.grid_cells

        grid_embeddings: Dict[Tuple[int, int], np.ndarray] = {}

        for gy in range(self.grid_cells):
            for gx in range(self.grid_cells):
                y0 = int(gy * block_h)
                y1 = int(min((gy + 1) * block_h, FH))
                x0 = int(gx * block_w)
                x1 = int(min((gx + 1) * block_w, FW))

                if y1 <= y0 or x1 <= x0:
                    continue

                block = flow_field[y0:y1, x0:x1, :]
                if block.size == 0:
                    continue

                mean_u = float(np.mean(block[:, :, 0]))
                mean_v = float(np.mean(block[:, :, 1]))

                if self.block_mode == "block_max":
                    mag = np.sqrt(block[:,:,0]**2 + block[:,:,1]**2)
                    max_idx = np.unravel_index(np.argmax(mag), block.shape[:2])
                    mean_u = float(block[max_idx[0], max_idx[1], 0])
                    mean_v = float(block[max_idx[0], max_idx[1], 1])

                norm_cx = (gx + 0.5) / self.grid_cells
                norm_cy = (gy + 0.5) / self.grid_cells

                emb = np.zeros(self.embed_dim, dtype=np.float32)
                emb[0] = np.clip(norm_cx, 0.0, 1.0)
                emb[1] = np.clip(norm_cy, 0.0, 1.0)
                emb[2] = np.clip(mean_u / (frame_w * 0.5 + 1.0), -1.0, 1.0)
                emb[3] = np.clip(mean_v / (frame_h * 0.5 + 1.0), -1.0, 1.0)

                grid_embeddings[(gx, gy)] = emb

        if self.block_mode == "hybrid":
            edge_embeddings = self._encode_edge_blocks(
                flow_field, FH, FW, block_h, block_w, frame_h, frame_w,
            )
            grid_embeddings.update(edge_embeddings)

        return grid_embeddings

    def _encode_edge_blocks(
        self, flow: np.ndarray, FH: int, FW: int,
        block_h: float, block_w: float,
        frame_h: int, frame_w: int,
    ) -> Dict[Tuple[int, int], np.ndarray]:
        mag = np.sqrt(flow[:,:,0]**2 + flow[:,:,1]**2)
        threshold = np.percentile(mag, 75)

        edge_embeddings: Dict[Tuple[int, int], np.ndarray] = {}
        for gy in range(self.grid_cells):
            for gx in range(self.grid_cells):
                y0 = int(gy * block_h)
                y1 = int(min((gy + 1) * block_h, FH))
                x0 = int(gx * block_w)
                x1 = int(min((gx + 1) * block_w, FW))
                if y1 <= y0 or x1 <= x0:
                    continue

                block_mag = mag[y0:y1, x0:x1]
                high_motion_mask = block_mag > threshold
                if np.sum(high_motion_mask) < 3:
                    continue

                block_u = flow[y0:y1, x0:x1, 0][high_motion_mask]
                block_v = flow[y0:y1, x0:x1, 1][high_motion_mask]

                edge_emb = np.zeros(self.embed_dim, dtype=np.float32)
                edge_emb[0] = (gx + 0.5) / self.grid_cells
                edge_emb[1] = (gy + 0.5) / self.grid_cells
                edge_emb[2] = np.clip(float(np.mean(block_u)) / (frame_w * 0.3 + 1.0), -1.0, 1.0)
                edge_emb[3] = np.clip(float(np.mean(block_v)) / (frame_h * 0.3 + 1.0), -1.0, 1.0)
                key = (gx + self.grid_cells * 2, gy + self.grid_cells * 2)
                edge_embeddings[key] = edge_emb

        return edge_embeddings

    def encode_bbox(
        self, bbox: Tuple[float, ...], label: str,
        confidence: float = 0.5,
    ) -> np.ndarray:
        x1, y1, x2, y2 = bbox[:4]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h_box = y2 - y1

        label_hash = abs(hash(label)) % 1000 / 1000.0

        emb = np.zeros(self.embed_dim, dtype=np.float32)
        emb[0] = np.clip(cx / 1920.0, 0.0, 1.0)
        emb[1] = np.clip(cy / 1080.0, 0.0, 1.0)
        emb[2] = np.clip(w / 1920.0, 0.0, 1.0)
        emb[3] = np.clip(h_box / 1080.0, 0.0, 1.0)
        emb[4] = confidence
        emb[5] = label_hash
        return emb


class SpatialCognitiveInject(BaseModule):
    """
    空间网格 → 认知矩阵 注入器

    映射策略:
      grid_cell(i,j) → entity_idx = (i * grid_w + j) % entity_dim
      → matrix[time_idx, entity_idx, :, :] EMA 写入 cell_embedding

      bbox实体  → entity_idx = hash(label) % entity_dim
      → matrix[time_idx, entity_idx, :, :] 实体嵌入

    双向: 认知矩阵中的 entity 切片也可以反向查询对应的空间位置
    """

    def __init__(self, entity_dim: int = 64, grid_cells: int = 16,
                 ema_alpha: float = 0.90):
        self.entity_dim = entity_dim
        self.grid_cells = grid_cells
        self.ema_alpha = ema_alpha
        self._entity_to_cell: Dict[int, Tuple[int, int]] = {}
        self._cell_to_entity: Dict[Tuple[int, int], int] = {}
        self._populate_mapping()

    def _populate_mapping(self):
        idx = 0
        for gy in range(self.grid_cells):
            for gx in range(self.grid_cells):
                if idx >= self.entity_dim:
                    break
                cell = (gx, gy)
                self._entity_to_cell[idx] = cell
                self._cell_to_entity[cell] = idx
                idx += 1

    def cell_to_entity_idx(self, gx: int, gy: int) -> int:
        return self._cell_to_entity.get((gx, gy), 0)

    def entity_to_cell(self, entity_idx: int) -> Optional[Tuple[int, int]]:
        return self._entity_to_cell.get(entity_idx)

    def inject_grid_to_matrix(
        self, matrix: np.ndarray,
        cell_embeddings: Dict[Tuple[int, int], np.ndarray],
        time_idx: int = 0,
    ) -> int:
        relation_dim = matrix.shape[2]
        state_dim = matrix.shape[3]

        count = 0
        for (gx, gy), emb in cell_embeddings.items():
            entity_idx = self._cell_to_entity.get((gx, gy))
            if entity_idx is None:
                continue

            emb_norm = float(np.linalg.norm(emb))
            if emb_norm < 1e-6:
                continue

            spatial_energy = np.clip(emb_norm / self.entity_dim, 0.0, 1.0)

            old = matrix[time_idx, entity_idx, :, :]
            new = spatial_energy * np.ones((relation_dim, state_dim), dtype=np.float32)

            new_keys = min(len(emb), relation_dim)
            for ki in range(new_keys):
                new[ki, :] *= (1.0 + 0.5 * np.clip(float(emb[ki]), -1.0, 1.0))

            matrix[time_idx, entity_idx, :, :] = (
                self.ema_alpha * old + (1 - self.ema_alpha) * new
            )
            count += 1
        return count

    def inject_entities_to_matrix(
        self, matrix: np.ndarray,
        detections: List[Dict[str, Any]],
        encoder: FlowGridEncoder,
        time_idx: int = 0,
    ) -> int:
        relation_dim = matrix.shape[2]
        state_dim = matrix.shape[3]

        count = 0
        for det in detections:
            label = det.get("label", "object")
            conf = det.get("confidence", 0.5)
            bbox = det.get("bbox")
            if bbox is None:
                continue

            entity_idx = abs(hash(label)) % self.entity_dim
            emb = encoder.encode_bbox(tuple(bbox), label, conf)
            emb_norm = float(np.linalg.norm(emb))
            entity_energy = np.clip(emb_norm / self.entity_dim * conf, 0.0, 1.0)

            old = matrix[time_idx, entity_idx, :, :]
            new = entity_energy * np.ones((relation_dim, state_dim), dtype=np.float32)
            for ki in range(min(len(emb), relation_dim)):
                new[ki, :] *= (1.0 + 0.5 * np.clip(float(emb[ki]), -1.0, 1.0))

            matrix[time_idx, entity_idx, :, :] = (
                self.ema_alpha * old + (1 - self.ema_alpha) * new
            )
            count += 1
        return count

    def extract_spatial_attention(
        self, matrix: np.ndarray, time_idx: int = 0,
    ) -> Dict[Tuple[int, int], float]:
        attention_map: Dict[Tuple[int, int], float] = {}
        for entity_idx in range(min(self.entity_dim, matrix.shape[1])):
            slice_data = matrix[time_idx, entity_idx, :, :]
            energy = float(np.sum(np.abs(slice_data)))
            cell = self._entity_to_cell.get(entity_idx)
            if cell is not None and energy > 0:
                attention_map[cell] = energy
        return attention_map


class FlowCognitiveBridge(BaseModule):
    """
    光流→空间网格→认知矩阵 统一桥接

    用法:
      bridge = FlowCognitiveBridge(entity_dim=64, grid_cells=16)
      bridge.inject_flow(flow_field, frame_h, frame_w)
      bridge.inject_detections(detections)
      bridge.update_cognitive_matrix(matrix, time_idx=0)
    """

    def __init__(self, entity_dim: int = 64, grid_cells: int = 16,
                 spatial_grid: Optional[Any] = None,
                 ema_alpha: float = 0.90, block_mode: str = "hybrid"):
        self.entity_dim = entity_dim
        self.grid_cells = grid_cells
        self.encoder = FlowGridEncoder(
            embed_dim=entity_dim, grid_cells=grid_cells,
            block_mode=block_mode,
        )
        self.injector = SpatialCognitiveInject(
            entity_dim=entity_dim, grid_cells=grid_cells,
            ema_alpha=ema_alpha,
        )

        self._spatial_grid = spatial_grid
        self._ensure_spatial_grid()

        self._last_flow_embedding: Optional[Dict[Tuple[int, int], np.ndarray]] = None
        self._last_detection_embeddings: List[np.ndarray] = []
        self._stats: Dict[str, int] = {"flow_injects": 0, "entity_injects": 0}

    def _ensure_spatial_grid(self):
        if self._spatial_grid is not None:
            return
        try:
            from common.L3_0_base.models_cognitive.spatial.spatiotemporal_axis import SpatialGrid
            self._spatial_grid = SpatialGrid(
                cell_size=1.0, grid_size=self.grid_cells * 2,
                embed_dim=self.entity_dim,
            )
            logger.info("auto-created SpatialGrid (%d cells, %d dim)",
                        self.grid_cells * self.grid_cells, self.entity_dim)
        except Exception as e:
            logger.warning("_ensure_spatial_grid 执行失败: %s", e)
            self._spatial_grid = None

    def inject_flow(self, flow_field: np.ndarray,
                    frame_h: int = 480, frame_w: int = 640,
                    time_idx: int = 0,
                    ) -> Dict[Tuple[int, int], np.ndarray]:
        grid_emb = self.encoder.encode_flow(flow_field, frame_h, frame_w)
        self._last_flow_embedding = grid_emb
        self._stats["flow_injects"] += 1

        if self._spatial_grid is not None:
            for (gx, gy), emb in grid_emb.items():
                phys_x = gx * (frame_w / self.grid_cells)
                phys_y = gy * (frame_h / self.grid_cells)
                try:
                    self._spatial_grid.set_cell(
                        phys_x, phys_y, emb,
                        label=f"flow_{gx}_{gy}",
                        object_id=f"flowcell_{gx}_{gy}",
                    )
                except Exception as e:
                    logger.warning("inject_flow 执行失败: %s", e)

        return grid_emb

    def inject_detections(self, detections: List[Dict[str, Any]],
                          frame_h: int = 480, frame_w: int = 640,
                          ) -> int:
        count = 0
        if self._spatial_grid is None:
            return count

        for det in detections:
            bbox = det.get("bbox")
            if bbox is None:
                continue
            label = det.get("label", "object")
            conf = det.get("confidence", 0.5)
            emb = self.encoder.encode_bbox(tuple(bbox), label, conf)

            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            try:
                self._spatial_grid.set_cell(
                    cx, cy, emb, label=label, object_id=det.get("label", "object"),
                )
                count += 1
            except Exception as e:
                logger.debug("inject_detections 执行失败: %s", e)

        self._stats["entity_injects"] += count
        return count

    def update_cognitive_matrix(self, matrix: np.ndarray,
                                 time_idx: int = 0) -> Dict[str, int]:
        flow_count = 0
        entity_count = 0

        if self._last_flow_embedding:
            flow_count = self.injector.inject_grid_to_matrix(
                matrix, self._last_flow_embedding, time_idx,
            )

        return {"flow_cells_written": flow_count, "entities_written": entity_count}

    def update_cognitive_matrix_full(
        self, matrix: np.ndarray, detections: List[Dict[str, Any]],
        time_idx: int = 0,
    ) -> Dict[str, int]:
        flow_count = 0
        entity_count = 0

        if self._last_flow_embedding:
            flow_count = self.injector.inject_grid_to_matrix(
                matrix, self._last_flow_embedding, time_idx,
            )

        entity_count = self.injector.inject_entities_to_matrix(
            matrix, detections, self.encoder, time_idx,
        )

        return {"flow_cells_written": flow_count, "entities_written": entity_count}

    def get_spatial_attention(self, matrix: np.ndarray,
                               time_idx: int = 0,
                               ) -> Dict[Tuple[int, int], float]:
        return self.injector.extract_spatial_attention(matrix, time_idx)

    def get_statistics(self) -> Dict[str, Any]:
        sg_stats = {}
        if self._spatial_grid is not None:
            try:
                sg_stats = self._spatial_grid.get_stats()
            except Exception as e:
                logger.warning("get_statistics 执行失败: %s", e)
        return {
            **self._stats,
            "spatial_grid": sg_stats,
            "last_flow_cells": len(self._last_flow_embedding) if self._last_flow_embedding else 0,
        }


def create_flow_bridge(entity_dim: int = 64, grid_cells: int = 16) -> FlowCognitiveBridge:
    return FlowCognitiveBridge(entity_dim=entity_dim, grid_cells=grid_cells)


def demo_flow_to_cognitive():
    print("=" * 56)
    print("光流→空间网格→认知矩阵 三向桥接演示")
    print("=" * 56)

    h, w = 480, 640
    np.random.seed(42)

    # 模拟光流: 左边向左移, 右边向右移
    flow = np.zeros((h, w, 2), dtype=np.float32)
    flow[:, :320, 0] = -2.0 + np.random.randn(h, 320) * 0.5
    flow[:, 320:, 0] = 3.0 + np.random.randn(h, 320) * 0.5
    flow[:, :, 1] = np.random.randn(h, w) * 0.3

    bridge = FlowCognitiveBridge(entity_dim=64, grid_cells=16)
    grid_emb = bridge.inject_flow(flow, frame_h=h, frame_w=w)

    print()
    print("[光流 → 网格] {} 个网格单元非零".format(len(grid_emb)))
    non_zero_cells = sum(1 for e in grid_emb.values() if np.sum(np.abs(e)) > 0.01)
    print("  活跃cell: {} (flow_u/flow_v > 0.01)".format(non_zero_cells))

    motion_left = sum(1 for e in grid_emb.values() if e[2] < -0.05)
    motion_right = sum(1 for e in grid_emb.values() if e[2] > 0.05)
    print("  左向运动: {} cells, 右向运动: {} cells".format(motion_left, motion_right))

    # 创建认知矩阵并注入
    matrix = np.zeros((64, 128, 64, 240), dtype=np.float32)
    detections = [
        {"label": "person", "confidence": 0.9,
         "bbox": (100, 200, 180, 400)},
        {"label": "car", "confidence": 0.85,
         "bbox": (400, 250, 600, 420)},
    ]

    result = bridge.update_cognitive_matrix_full(matrix, detections, time_idx=0)
    print()
    print("[网格 → 认知矩阵]")
    print("  光流cells写入: {} 实体写入: {}".format(
        result["flow_cells_written"], result["entities_written"]))

    matrix_norm = float(np.sum(np.abs(matrix[0, :, :, :])))
    print("  matrix[0] 活跃度: {:.3f} (0=空, >0=已注入)".format(matrix_norm))

    # 空间注意力反向提取
    attention = bridge.get_spatial_attention(matrix, time_idx=0)
    print()
    print("[认知矩阵 → 空间注意力] {} 个活跃区域".format(len(attention)))
    top3 = sorted(attention.items(), key=lambda x: -x[1])[:3]
    for cell, energy in top3:
        print("  cell({},{}) energy={:.4f}".format(cell[0], cell[1], energy))

    print()
    sg_stats = bridge.get_statistics().get("spatial_grid", {})
    print("[空间网格] total_cells={} objects={}".format(
        sg_stats.get("total_cells", "?"),
        sg_stats.get("objects", "?"),
    ))

    print()
    print("=" * 56)
    print("光流→网格→认知 桥接完成 ✅")
    print("  (H,W,2) → grid_embedding → matrix[entity,relation,state]")
    print("  matrix → spatial_attention → 反向定位空间热区")
    print("=" * 56)


__all__ = [
    "FlowGridEncoder", "SpatialCognitiveInject",
    "FlowCognitiveBridge", "create_flow_bridge",
    "demo_flow_to_cognitive",
]
