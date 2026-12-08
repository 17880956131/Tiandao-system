# -*- coding: utf-8 -*-
"""光流→画笔动作逆向映射引擎

将光流场（像素运动向量）逆向映射为离散画笔动作序列。

核心公式:
  flow[u,v] = (dx, dy) 像素位移 → 画笔动作(move_dx, move_dy, pressure_delta, color_delta)

映射策略:
  1. 光流幅值阈值裁剪 → 只处理运动显著的像素区域
  2. 聚类分块 → 将相似运动方向的像素分为同一笔触
  3. 笔触排序 → 按从大到小、从主干到细节的顺序排列
  4. 动作序列生成 → 每笔触→{起点, 终点, 压力, 颜色, 粗细}

逆向设计（与传统光流用途相反）:
  传统: 图像A→图像B 的像素运动 = 观察到的运动
  绘画: 当前画布→目标画布 的像素差异 = 需要补画/修正的区域

用法:
  mapper = FlowToActionMapper(canvas_size=(256, 256))
  actions = mapper.flow_to_actions(current_canvas, target_canvas)
  # → [{"action": "stroke", "from": (10,20), "to": (45,60), ...}]
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("FlowToAction")


@dataclass
class BrushStroke:
    from_pos: Tuple[int, int]
    to_pos: Tuple[int, int]
    color: Tuple[float, float, float]
    thickness: float
    pressure: float
    segment_order: int = 0

    def to_action(self) -> Dict[str, Any]:
        return {
            "action": "stroke",
            "from": list(self.from_pos),
            "to": list(self.to_pos),
            "color": [round(c, 3) for c in self.color],
            "thickness": round(self.thickness, 2),
            "pressure": round(self.pressure, 2),
            "order": self.segment_order,
        }


@dataclass
class BrushAction:
    action_type: str
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action_type, **self.params}


class FlowBlob(BaseModule):
    """光流聚类块 — 一组方向相似的像素运动"""

    def __init__(self, blob_id: int):
        self.blob_id = blob_id
        self.pixel_indices: List[Tuple[int, int]] = []
        self.flow_sum = np.zeros(2, dtype=np.float32)
        self.pixel_count = 0
        self.mean_color = np.zeros(3, dtype=np.float32)

    def add(self, y: int, x: int, flow: np.ndarray,
             color: np.ndarray):
        self.pixel_indices.append((y, x))
        self.flow_sum += flow
        self.mean_color += color
        self.pixel_count += 1

    @property
    def mean_flow(self) -> np.ndarray:
        if self.pixel_count == 0:
            return np.zeros(2, dtype=np.float32)
        return self.flow_sum / self.pixel_count

    @property
    def avg_color(self) -> np.ndarray:
        if self.pixel_count == 0:
            return np.array([0.0, 0.0, 0.0])
        return self.mean_color / self.pixel_count

    @property
    def magnitude(self) -> float:
        flow = self.mean_flow
        return float(np.sqrt(flow[0]**2 + flow[1]**2))

    @property
    def centroid(self) -> Tuple[float, float]:
        if not self.pixel_indices:
            return (0.0, 0.0)
        ys = [p[0] for p in self.pixel_indices]
        xs = [p[1] for p in self.pixel_indices]
        return (float(np.mean(ys)), float(np.mean(xs)))


class FlowToActionMapper(BaseModule):
    """光流→画笔动作 映射器

    将光流场转换为离散画笔动作序列:
      flow[u,v] → 阈值裁剪 → 聚类分块 → 笔触排序 → 动作序列生成
    """

    def __init__(self, canvas_size: Tuple[int, int] = (256, 256),
                 flow_threshold: float = 0.05,
                 max_strokes: int = 50,
                 min_blob_size: int = 15):
        self.canvas_size = canvas_size
        self.height, self.width = canvas_size
        self.flow_threshold = flow_threshold
        self.max_strokes = max_strokes
        self.min_blob_size = min_blob_size
        self._step = 0

    def compute_flow_field(self, current: np.ndarray,
                            target: np.ndarray) -> np.ndarray:
        """计算当前画布到目标画布的"逆向光流"

        返回 [H, W, 2] 光流场，每个像素(u,v)=(dx,dy)表示
        当前像素需要移动(dx,dy)才能到达目标位置对应的颜色。

        由于这不是真正的时间序列光流而是像素差异引导:
        flow = (target_pixel - current_pixel) 的差异间接引导
        更精确地说，使用颜色梯度引导运动方向。
        """
        curr = np.atleast_3d(current).astype(np.float32)
        targ = np.atleast_3d(target).astype(np.float32)

        if curr.max() > 1.0:
            curr = curr / 255.0
        if targ.max() > 1.0:
            targ = targ / 255.0

        H, W = min(curr.shape[0], targ.shape[0]), min(
            curr.shape[1], targ.shape[1])

        diff = targ[:H, :W, :3] - curr[:H, :W, :3]
        diff_gray = np.mean(np.abs(diff), axis=2)

        flow = np.zeros((H, W, 2), dtype=np.float32)
        clip_gray = np.clip(diff_gray, 0.0, 1.0)

        gy, gx = np.gradient(clip_gray)
        flow[..., 0] = gx * 2.0
        flow[..., 1] = gy * 2.0

        rgb_grad_y = np.zeros((H, W, 3), dtype=np.float32)
        rgb_grad_x = np.zeros((H, W, 3), dtype=np.float32)
        for c in range(3):
            gy_c, gx_c = np.gradient(diff[:, :, c])
            rgb_grad_y[:, :, c] = gy_c
            rgb_grad_x[:, :, c] = gx_c

        color_grad_mag = np.sqrt(
            rgb_grad_y.sum(axis=2)**2 + rgb_grad_x.sum(axis=2)**2)
        color_grad_mag = color_grad_mag / (color_grad_mag.max() + 1e-8)

        flow[..., 0] += (rgb_grad_x.sum(axis=2) *
                          color_grad_mag) * 0.5
        flow[..., 1] += (rgb_grad_y.sum(axis=2) *
                          color_grad_mag) * 0.5

        mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2) + 1e-8
        scale = np.clip(diff_gray * 3.0, 0.0, 1.0)
        flow[..., 0] = flow[..., 0] / mag * scale
        flow[..., 1] = flow[..., 1] / mag * scale

        return flow.astype(np.float32)

    def flow_to_actions(self, current_canvas: np.ndarray,
                         target_canvas: np.ndarray,
                         region_mask: np.ndarray = None
                         ) -> List[Dict[str, Any]]:
        """主接口: 光流场 → 画笔动作序列

        Args:
            current_canvas: [H, W, 3] 当前画布
            target_canvas:  [H, W, 3] 目标画布
            region_mask:    [H, W] 差异区域掩码 (None=全图)

        Returns:
            动作序列列表
        """
        self._step += 1

        flow = self.compute_flow_field(current_canvas, target_canvas)
        flow_mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)

        H, W = flow.shape[:2]
        curr = np.atleast_3d(current_canvas).astype(np.float32)
        targ = np.atleast_3d(target_canvas).astype(np.float32)

        if curr.max() > 1.0:
            curr = curr / 255.0
        if targ.max() > 1.0:
            targ = targ / 255.0

        if region_mask is not None:
            region = region_mask.astype(bool)[:H, :W]
        else:
            region = np.ones((H, W), dtype=bool)

        active = (flow_mag > self.flow_threshold) & region

        if active.sum() < self.min_blob_size:
            return []

        blobs = self._cluster_flow(flow, curr, targ, active, H, W)
        strokes = self._blobs_to_strokes(blobs)
        actions = [s.to_action() for s in strokes[:self.max_strokes]]

        return actions

    def _cluster_flow(self, flow: np.ndarray,
                       curr: np.ndarray, targ: np.ndarray,
                       active: np.ndarray,
                       H: int, W: int) -> List[FlowBlob]:
        """简单连通域聚类 — 将连通的活跃像素聚为笔触块"""
        visited = np.zeros((H, W), dtype=bool)
        blobs: List[FlowBlob] = []
        blob_id = 0

        for y in range(1, H - 1):
            for x in range(1, W - 1):
                if not active[y, x] or visited[y, x]:
                    continue

                blob = FlowBlob(blob_id)
                blob_id += 1
                queue = [(y, x)]
                visited[y, x] = True

                while queue and blob.pixel_count < 5000:
                    cy, cx = queue.pop(0)
                    blob.add(cy, cx, flow[cy, cx],
                              targ[cy, cx, :3])

                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = cy + dy, cx + dx
                            if (0 <= ny < H and 0 <= nx < W
                                and active[ny, nx]
                                    and not visited[ny, nx]):
                                visited[ny, nx] = True
                                queue.append((ny, nx))

                if blob.pixel_count >= self.min_blob_size:
                    blobs.append(blob)

        blobs.sort(key=lambda b: -b.magnitude)
        return blobs

    def _blobs_to_strokes(self,
                           blobs: List[FlowBlob]) -> List[BrushStroke]:
        """聚类块 → 笔触对象"""
        strokes = []
        for i, blob in enumerate(blobs):
            cy, cx = blob.centroid
            fy, fx = blob.mean_flow
            end_x = int(np.clip(cx + fx * 8, 0, self.width - 1))
            end_y = int(np.clip(cy + fy * 8, 0, self.height - 1))

            # 如果终点和起点太近，至少移动1个像素
            if abs(end_x - int(cx)) < 1 and abs(end_y - int(cy)) < 1:
                end_x = int(np.clip(cx + np.sign(fx) * 3 if abs(fx) > 0.01
                                     else cx + 1, 0, self.width - 1))
                end_y = int(np.clip(cy + np.sign(fy) * 3 if abs(fy) > 0.01
                                     else cy + 1, 0, self.height - 1))

            color = np.clip(blob.avg_color, 0.2, 1.0)
            thickness = max(
                0.5, min(5.0, np.sqrt(blob.pixel_count) * 0.8))
            pressure = min(1.0, blob.magnitude * 3.0 + 0.2)

            strokes.append(BrushStroke(
                from_pos=(int(cx), int(cy)),
                to_pos=(end_x, end_y),
                color=(float(color[0]), float(
                    color[1]), float(color[2])),
                thickness=round(thickness, 2),
                pressure=round(pressure, 2),
                segment_order=i,
            ))

        return strokes

    def compute_difference_region(self, current: np.ndarray,
                                   target: np.ndarray,
                                   diff_threshold: float = 0.08
                                   ) -> np.ndarray:
        """计算需要修正的差异区域掩码

        Returns:
            [H, W] bool阵列 (True = 需要修正)
        """
        curr = np.atleast_3d(current).astype(np.float32)
        targ = np.atleast_3d(target).astype(np.float32)
        if curr.max() > 1.0:
            curr = curr / 255.0
        if targ.max() > 1.0:
            targ = targ / 255.0

        H, W = min(curr.shape[0], targ.shape[0]), min(
            curr.shape[1], targ.shape[1])
        diff = np.mean(np.abs(targ[:H, :W, :3] - curr[:H, :W, :3]), axis=2)

        return diff > diff_threshold

    def get_flow_stats(self, flow: np.ndarray) -> Dict[str, Any]:
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        return {
            "mean_magnitude": round(float(np.mean(mag)), 4),
            "max_magnitude": round(float(np.max(mag)), 4),
            "active_ratio": round(
                float((mag > self.flow_threshold).sum()) / max(mag.size, 1), 4),
            "mean_direction_degrees": round(
                float(np.arctan2(
                    np.mean(flow[..., 1]), np.mean(flow[..., 0]) + 1e-8
                ) * 180 / np.pi), 1),
        }

    def reset(self):
        self._step = 0
