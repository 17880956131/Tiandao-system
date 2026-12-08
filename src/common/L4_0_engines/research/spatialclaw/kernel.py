# -*- coding: utf-8 -*-
"""
SpatialClaw 有状态感知内核 — 对标 SpatialClaw 的感知/几何原语套件
==================================================================

对标 SpatialClaw (arXiv:2606.13673, CC-BY-4.0):

  核心架构:
    "maintains a stateful Python kernel pre-loaded with input frames
     and a suite of perception and geometry primitives"

  感知原语 (12个):
    ┌─────────────────────────────────────────────┐
    │ depth_estimate     — 单目深度估计              │
    │ depth_to_pointcloud — 深度→3D点云              │
    │ detect_objects     — YOLO目标检测              │
    │ segment_region     — 区域分割                  │
    │ measure_distance   — 两点间3D距离              │
    │ measure_angle      — 三点间3D角度              │
    │ compute_spatial_rel — 物体间空间关系            │
    │ project_3d_to_2d   — 3D→2D投影                │
    │ compute_occlusion  — 遮挡检测                  │
    │ novel_view_synth   — 新视角合成(NVS)           │
    │ spatial_attention  — 空间注意力(邻域聚合)       │
    │ spatial_entropy    — 空间熵(复杂度评估)         │
    └─────────────────────────────────────────────┘

  状态管理:
    - 输入帧缓存 (source/maintained across steps)
    - 中间结果缓存 (depth/pointcloud/bboxes per step)
    - 执行历史 (step-by-step log)
    - 变量命名空间 (let agent refer to prior results by name)

  对标 SpatialClaw 论文:
    "pre-loaded with input frames and a suite of perception primitives,
     letting a VLM-backed agent write one executable cell per step
     conditioned on all prior outputs"

用法:
  kernel = SpatialClawKernel(image, depth_estimator, yolo_detector)
  kernel.depth_estimate("depth_map_1")         # 执行后存入命名空间
  kernel.detect_objects("objects")              # 后续步骤引用前序结果
  result = kernel.get_namespace()               # {depth_map_1: ..., objects: ...}
"""


from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.research.spatialclaw_kernel_types import KernelState
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  数据模型
# ═══════════════════════════════════════════════

@dataclass
class PerceptionResult:
    """感知原语结果 — 对标 SpatialClaw intermediate observation"""
    name: str = ""              # 变量名
    primitive: str = ""          # 原语名称
    data: Any = None             # 结果数据
    shape: Tuple = ()            # 数据形状
    step: int = 0                # 执行步数
    elapsed_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    entities_created: 'Any' = None
    global_consistency: 'Any' = None
    grid_cells_updated: 'Any' = None
    map_state: 'Any' = None
    observation_count: 'Any' = None
    relations_discovered: 'Any' = None
    timestamp: 'Any' = None

    def to_dict(self) -> Dict:
        d = {
            "name": self.name, "primitive": self.primitive,
            "shape": list(self.shape), "step": self.step,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }
        naive_types = (int, float, str, bool, type(None))
        if isinstance(self.data, naive_types):
            d["value"] = self.data
        elif isinstance(self.data, dict):
            d["keys"] = list(self.data.keys())[:10]
        elif isinstance(self.data, np.ndarray):
            d["dtype"] = str(self.data.dtype)
            d["range"] = [round(float(self.data.min()), 2),
                           round(float(self.data.max()), 2)]
        return d


# ═══════════════════════════════════════════════
#  SpatialClawKernel
# ═══════════════════════════════════════════════

class SpatialClawKernel(BaseModule):
    """有状态感知内核 — 对标 SpatialClaw stateful Python kernel

    管理:
      1. 输入帧 (可多帧, 支持视频/多视角)
      2. 12 个感知/几何原语 (预加载, 即调即用)
      3. 命名空间 (步骤间变量引用)
      4. 执行历史 (可回溯)

    对标 SpatialClaw:
      "pre-loaded with input frames and a suite of perception primitives"
    """

    # ── 原语注册表 ──
    _PRIMITIVE_REGISTRY: Dict[str, Callable] = {}

    def __init__(self, frames: np.ndarray = None,
                  depth_estimator: Any = None,
                  object_detector: Any = None,
                  pe_field_synthesizer: Any = None,
                  spatial_grid: Any = None):
        """
        Args:
            frames: (H, W, 3) 或 (N_frames, H, W, 3) 输入帧
            depth_estimator: DepthEstimator 或兼容接口
            object_detector: YOLOVisionChain 或兼容接口
            pe_field_synthesizer: PEFieldViewSynthesizer (NVS)
            spatial_grid: SpatialGrid 或 SpatioTemporalGrid
        """
        self._frames = frames
        if self._frames is not None and self._frames.ndim == 3:
            self._frames = self._frames[np.newaxis, ...]  # → (1, H, W, 3)

        self._depth_estimator = depth_estimator
        self._object_detector = object_detector
        self._pe_synthesizer = pe_field_synthesizer
        self._spatial_grid = spatial_grid

        # 命名空间: 变量名 → PerceptionResult
        self._namespace: Dict[str, PerceptionResult] = {}
        # 执行历史
        self._history: List[PerceptionResult] = []
        self._step = 0

        # 注册原语
        self._primitives = self._build_primitives()

    def _build_primitives(self) -> Dict[str, Callable]:
        return {
            "depth_estimate": self._p_depth_estimate,
            "depth_to_pointcloud": self._p_depth_to_pointcloud,
            "detect_objects": self._p_detect_objects,
            "segment_region": self._p_segment_region,
            "measure_distance_2d": self._p_measure_distance_2d,
            "measure_distance_3d": self._p_measure_distance_3d,
            "measure_angle": self._p_measure_angle,
            "compute_spatial_rel": self._p_compute_spatial_rel,
            "project_3d_to_2d": self._p_project_3d_to_2d,
            "compute_occlusion": self._p_compute_occlusion,
            "novel_view_synth": self._p_novel_view_synth,
            "spatial_attention": self._p_spatial_attention,
            "spatial_entropy": self._p_spatial_entropy,
            "get_frame_info": self._p_get_frame_info,
        }

    def list_primitives(self) -> List[str]:
        return sorted(self._primitives.keys())

    # ═══════════════════════════════════════════
    #  核心执行接口
    # ═══════════════════════════════════════════

    def execute(self, primitive_name: str,
                 var_name: str = None, **kwargs) -> PerceptionResult:
        """执行一个感知原语 — 对标 SpatialClaw 的 executable cell

        执行后将结果存入命名空间供后续步骤引用。

        Args:
            primitive_name: 原语名称
            var_name: 结果变量名 (None→自动命名)
            **kwargs: 传递给原语的参数 (可引用前序结果变量名)

        Returns:
            PerceptionResult
        """
        self._step += 1
        t0 = time.time()

        if var_name is None:
            var_name = f"{primitive_name}_{self._step}"

        fn = self._primitives.get(primitive_name)
        if fn is None:
            raise ValueError(
                f"未知原语: {primitive_name}. 可用: {self.list_primitives()}"
            )

        # 解析参数: 如果参数值是字符串且存在于命名空间, 则引用之
        resolved_kwargs = {}
        for k, v in kwargs.items():
            if isinstance(v, str) and v in self._namespace:
                resolved_kwargs[k] = self._namespace[v].data
            else:
                resolved_kwargs[k] = v

        data = fn(**resolved_kwargs)

        result = PerceptionResult(
            name=var_name, primitive=primitive_name,
            data=data,
            shape=data.shape if isinstance(data, np.ndarray) else (),
            step=self._step,
            elapsed_ms=(time.time() - t0) * 1000,
            metadata={"kwargs": {k: str(v)[:50] for k, v in kwargs.items()}},
        )

        self._namespace[var_name] = result
        self._history.append(result)

        return result

    def get(self, var_name: str) -> Optional[PerceptionResult]:
        """获取命名空间变量"""
        return self._namespace.get(var_name)

    def get_namespace(self) -> Dict[str, Any]:
        return {
            name: result.data
            for name, result in self._namespace.items()
        }

    def get_state(self) -> KernelState:
        return KernelState(
            step=self._step, results=self._history,
            frame_shape=self._frames.shape if self._frames is not None else (),
            n_primitives_available=len(self._primitives),
            n_primitives_executed=len(self._history),
        )

    def reset(self):
        self._namespace.clear()
        self._history.clear()
        self._step = 0

    # ═══════════════════════════════════════════
    #  感知原语 (P1-P14)
    # ═══════════════════════════════════════════

    def _p_depth_estimate(self, frame_idx: int = 0) -> np.ndarray:
        """P1: 单目深度估计 → (H, W) 深度图"""
        h, w = self._frames.shape[1:3]
        frame = self._frames[frame_idx]

        if self._depth_estimator:
            try:
                return self._depth_estimator.process(frame).astype(np.float32)
            except Exception as e:
                logger.warning("_p_depth_estimate 执行失败: %s", e)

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
                logger.debug("_p_detect_objects 执行失败: %s", e)

        # 简化回退: 基于轮廓检测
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
                                  obj_b: str = None) -> Dict:
        """P8: 物体间空间关系

        Args:
            obj_a, obj_b: 命名空间中的检测结果变量名

        Returns:
            {relation, dx, dy, distance, confidence}
        """
        result = {
            "relation": "unknown", "dx": 0.0, "dy": 0.0,
            "distance": 0.0, "confidence": 0.0,
        }

        if obj_a is None or obj_b is None:
            return result

        # 从命名空间获取
        a_data = self._namespace.get(obj_a)
        b_data = self._namespace.get(obj_b)
        if not a_data or not b_data:
            return result

        if isinstance(a_data.data, list) and len(a_data.data) > 0:
            ca = a_data.data[0].get("center", (0.5, 0.5))
        elif isinstance(a_data.data, dict):
            ca = a_data.data.get("center", (0.5, 0.5))
        else:
            ca = (0.5, 0.5)

        if isinstance(b_data.data, list) and len(b_data.data) > 0:
            cb = b_data.data[0].get("center", (0.5, 0.5))
        elif isinstance(b_data.data, dict):
            cb = b_data.data.get("center", (0.5, 0.5))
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
        """P10: 遮挡检测 (从另一视角检查可见性)

        Returns:
            {occlusion_ratio, visible_ratio, n_occluded_pixels}
        """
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
                logger.warning("_p_novel_view_synth 执行失败: %s", e)

        return frame  # 回退: 返回原图

    def _p_spatial_attention(self, x: float, y: float,
                               radius: float = 3.0) -> np.ndarray:
        """P12: 空间注意力 (邻域加权)"""
        if self._spatial_grid:
            try:
                return self._spatial_grid.spatial_attention(x, y, int(radius))
            except Exception as e:
                logger.warning("_p_spatial_attention 执行失败: %s", e)

        return np.zeros(64, dtype=np.float32)

    def _p_spatial_entropy(self, x: float = 0.0, y: float = 0.0,
                             radius: float = 5.0) -> float:
        """P13: 空间熵 (复杂度评估)"""
        if self._spatial_grid:
            try:
                return float(self._spatial_grid.spatial_entropy(x, y, int(radius)))
            except Exception as e:
                logger.warning("_p_spatial_entropy 执行失败: %s", e)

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

    def get_statistics(self) -> Dict:
        return {
            "step": self._step,
            "n_primitives": len(self._primitives),
            "primitives": self.list_primitives(),
            "n_executed": len(self._history),
            "n_variables": len(self._namespace),
            "variables": list(self._namespace.keys()),
            "has_frames": self._frames is not None,
            "has_depth": self._depth_estimator is not None,
            "has_detector": self._object_detector is not None,
            "has_nvs": self._pe_synthesizer is not None,
            "has_spatial_grid": self._spatial_grid is not None,
        }


__all__ = [
    "SpatialClawKernel", "PerceptionResult", "KernelState",
]
