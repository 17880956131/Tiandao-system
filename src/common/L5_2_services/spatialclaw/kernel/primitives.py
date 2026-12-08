# -*- coding: utf-8 -*-
"""
spatialclaw_kernel_primitives.py — SpatialClaw 感知原语实现
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
import time
from typing import Any, Dict, List, Tuple

import numpy as np


import logging
_logger = logging.getLogger(__name__)
class SpatialClawPrimitives(BaseModule):
    """感知原语集合 — 14个感知/几何原语实现"""

    def __init__(self, frames, depth_estimator, object_detector,
                 pe_synthesizer, spatial_grid):
        self._frames = frames
        self._depth_estimator = depth_estimator
        self._object_detector = object_detector
        self._pe_synthesizer = pe_synthesizer
        self._spatial_grid = spatial_grid

    def _p_depth_estimate(self, frame_idx: int = 0) -> np.ndarray:
        """P1: 单目深度估计 → (H, W) 深度图"""
        h, w = self._frames.shape[1:3]
        frame = self._frames[frame_idx]

        if self._depth_estimator:
            try:
                return self._depth_estimator.process(frame).astype(np.float32)
            except Exception as e:
                _logger.debug("_p_depth_estimate 操作失败: %s", e)

        gray = np.mean(frame, axis=-1)
        return (1.0 - gray / 255.0 + 0.05).astype(np.float32)

    def _p_depth_to_pointcloud(self, depth_map: np.ndarray = None,
                                 focal_length: float = None,
                                 frame_idx: int = 0) -> np.ndarray:
        """P2: 深度图 → 3D 点云 → (H, W, 3)"""
        if depth_map is None:
            depth_map = self._p_depth_estimate(frame_idx)

        H, W = depth_map.shape
        fx = focal_length or (max(H, W) * 1.2)
        fy = fx
        cx, cy = W / 2, H / 2

        u = np.arange(W, dtype=np.float32)
        v = np.arange(H, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)

        X = (uu - cx) * depth_map / fx
        Y = (vv - cy) * depth_map / fy
        Z = depth_map

        return np.stack([X, Y, Z], axis=-1).astype(np.float32)

    def _p_detect_objects(self, frame_idx: int = 0,
                            conf_threshold: float = 0.25) -> List[Dict]:
        """P3: 目标检测 → [{label, confidence, bbox, center}]"""
        frame = self._frames[frame_idx]

        if self._object_detector:
            try:
                results = self._object_detector.detect(frame, conf_threshold)
                return [
                    {
                        "label": r.get("label", r.get("class_name", "object")),
                        "confidence": r.get("confidence", 0.5),
                        "bbox": r.get("bbox", (0, 0, 100, 100)),
                        "center": r.get("center", (0.5, 0.5)),
                    }
                    for r in results
                ]
            except Exception as e:
                _logger.debug("_p_detect_objects 操作失败: %s", e)

        gray = np.mean(frame, axis=-1).astype(np.uint8)
        return [
            {"label": "object", "confidence": 0.5,
             "bbox": (0, 0, gray.shape[1], gray.shape[0]),
             "center": (0.5, 0.5)},
        ]

    def _p_segment_region(self, x: float = 0.0, y: float = 0.0,
                            radius: float = 50.0, frame_idx: int = 0) -> np.ndarray:
        """P4: 区域分割 (简单矩形掩码) → (H, W) bool mask"""
        H, W = self._frames.shape[1:3]
        mask = np.zeros((H, W), dtype=np.bool_)
        xi, yi = int(x * W), int(y * H)
        r_i = int(radius)
        x0, x1 = max(0, xi - r_i), min(W, xi + r_i)
        y0, y1 = max(0, yi - r_i), min(H, yi + r_i)
        mask[y0:y1, x0:x1] = True
        return mask

    def _p_measure_distance_2d(self, p1: Tuple[float, float],
                                  p2: Tuple[float, float]) -> float:
        """P5: 2D 像素距离"""
        return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))

    def _p_measure_distance_3d(self, p1_2d: Tuple[float, float],
                                  p2_2d: Tuple[float, float],
                                  depth_map: np.ndarray = None) -> float:
        """P6: 3D 空间距离 (从深度图采样)"""
        if depth_map is None:
            depth_map = self._p_depth_estimate()

        H, W = depth_map.shape
        x1_i = int(np.clip(p1_2d[0] * W, 0, W - 1))
        y1_i = int(np.clip(p1_2d[1] * H, 0, H - 1))
        x2_i = int(np.clip(p2_2d[0] * W, 0, W - 1))
        y2_i = int(np.clip(p2_2d[1] * H, 0, H - 1))

        d1 = depth_map[y1_i, x1_i]
        d2 = depth_map[y2_i, x2_i]

        fx = H * 1.2
        p1_3d = np.array([
            (p1_2d[0] * W - W / 2) * d1 / fx,
            (p1_2d[1] * H - H / 2) * d1 / fx,
            d1,
        ])
        p2_3d = np.array([
            (p2_2d[0] * W - W / 2) * d2 / fx,
            (p2_2d[1] * H - H / 2) * d2 / fx,
            d2,
        ])

        return float(np.linalg.norm(p1_3d - p2_3d))

    def _p_measure_angle(self, p1: Tuple[float, float],
                           p2: Tuple[float, float],
                           p3: Tuple[float, float]) -> float:
        """P7: 三点间角度 (p2为顶点)"""
        v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
        cos_angle = np.dot(v1, v2) / (
            np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8
        )
        return float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))

    def _p_compute_spatial_rel(self, obj_a: str = None,
                                  obj_b: str = None,
                                  namespace: Dict = None) -> Dict:
        """P8: 物体间空间关系"""
        result = {
            "relation": "unknown", "dx": 0.0, "dy": 0.0,
            "distance": 0.0, "confidence": 0.0,
        }

        if obj_a is None or obj_b is None:
            return result

        a_data = namespace.get(obj_a) if namespace else None
        b_data = namespace.get(obj_b) if namespace else None
        if not a_data or not b_data:
            return result

        a_data = a_data.data if hasattr(a_data, 'data') else a_data
        b_data = b_data.data if hasattr(b_data, 'data') else b_data

        if isinstance(a_data, list) and len(a_data) > 0:
            ca = a_data[0].get("center", (0.5, 0.5))
        elif isinstance(a_data, dict):
            ca = a_data.get("center", (0.5, 0.5))
        else:
            ca = (0.5, 0.5)

        if isinstance(b_data, list) and len(b_data) > 0:
            cb = b_data[0].get("center", (0.5, 0.5))
        elif isinstance(b_data, dict):
            cb = b_data.get("center", (0.5, 0.5))
        else:
            cb = (0.5, 0.5)

        dx = ca[0] - cb[0]
        dy = ca[1] - cb[1]
        dist = np.sqrt(dx**2 + dy**2)

        abs_dx, abs_dy = abs(dx), abs(dy)
        if abs_dx < 0.1 and abs_dy < 0.1:
            relation = "same_position"
        elif abs_dy > abs_dx:
            relation = "below" if dy > 0 else "above"
        else:
            relation = "right_of" if dx > 0 else "left_of"

        result["relation"] = relation
        result["dx"] = round(float(dx), 4)
        result["dy"] = round(float(dy), 4)
        result["distance"] = round(float(dist), 4)
        result["confidence"] = round(min(1.0, 0.6 + 0.4 * abs_dx), 3)

        return result

    def _p_project_3d_to_2d(self, points_3d: np.ndarray = None,
                               frame_idx: int = 0) -> np.ndarray:
        """P9: 3D 点云 → 2D 投影"""
        if points_3d is None:
            points_3d = self._p_depth_to_pointcloud()

        H, W = points_3d.shape[:2]
        fx = H * 1.2
        fy = fx
        cx, cy = W / 2, H / 2

        X, Y, Z = points_3d[..., 0], points_3d[..., 1], points_3d[..., 2]
        valid = Z > 0.01

        u = np.zeros_like(X) - 1
        v = np.zeros_like(Y) - 1
        u[valid] = X[valid] * fx / Z[valid] + cx
        v[valid] = Y[valid] * fy / Z[valid] + cy

        u = np.clip(u / W, 0, 1)
        v = np.clip(v / H, 0, 1)

        return np.stack([u, v], axis=-1).astype(np.float32)

    def _p_compute_occlusion(self, depth_map: np.ndarray = None,
                               phi: float = 10.0, theta: float = 0.0
                               ) -> Dict:
        """P10: 遮挡检测 (从另一视角检查可见性)"""
        if depth_map is None:
            depth_map = self._p_depth_estimate()

        H, W = depth_map.shape
        pc = self._p_depth_to_pointcloud(depth_map)

        phi_r = np.deg2rad(phi)
        theta_r = np.deg2rad(theta)
        cp, sp = np.cos(phi_r), np.sin(phi_r)
        ct, st = np.cos(theta_r), np.sin(theta_r)

        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])

        R = Rx @ Ry
        pc_flat = pc.reshape(-1, 3)
        transformed = pc_flat @ R.T
        Z_new = transformed[:, 2].reshape(H, W)

        occlusion_mask = Z_new < 0.01
        n_occluded = int(occlusion_mask.sum())
        ratio = n_occluded / (H * W)

        return {
            "occlusion_ratio": round(ratio, 4),
            "visible_ratio": round(1.0 - ratio, 4),
            "n_occluded_pixels": n_occluded,
        }

    def _p_novel_view_synth(self, phi: float = -5.0, theta: float = 5.0,
                              distance: float = 1.0, frame_idx: int = 0
                              ) -> np.ndarray:
        """P11: 新视角合成 → (H, W, 3)"""
        frame = self._frames[frame_idx]

        if self._pe_synthesizer:
            try:
                result = self._pe_synthesizer.synthesize(
                    frame, phi=phi, theta=theta, distance=distance,
                )
                return result.novel_view
            except Exception as e:
                _logger.debug("_p_novel_view_synth 操作失败: %s", e)

        return frame

    def _p_spatial_attention(self, x: float, y: float,
                               radius: float = 3.0) -> np.ndarray:
        """P12: 空间注意力 (邻域加权)"""
        if self._spatial_grid:
            try:
                return self._spatial_grid.spatial_attention(x, y, int(radius))
            except Exception as e:
                _logger.debug("_p_spatial_attention 操作失败: %s", e)

        return np.zeros(64, dtype=np.float32)

    def _p_spatial_entropy(self, x: float = 0.0, y: float = 0.0,
                             radius: float = 5.0) -> float:
        """P13: 空间熵 (复杂度评估)"""
        if self._spatial_grid:
            try:
                return float(self._spatial_grid.spatial_entropy(x, y, int(radius)))
            except Exception as e:
                _logger.debug("_p_spatial_entropy 操作失败: %s", e)

        return 0.5

    def _p_get_frame_info(self, frame_idx: int = 0) -> Dict:
        """P14: 获取帧基本信息"""
        if self._frames is None:
            return {"n_frames": 0, "shape": (), "dtype": "none"}
        return {
            "n_frames": self._frames.shape[0],
            "shape": list(self._frames.shape),
            "dtype": str(self._frames.dtype),
            "h": int(self._frames.shape[1]),
            "w": int(self._frames.shape[2]),
            "channels": int(self._frames.shape[3]),
        }


__all__ = ["SpatialClawPrimitives"]
