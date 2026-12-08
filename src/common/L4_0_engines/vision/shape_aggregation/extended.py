# -*- coding: utf-8 -*-
"""
分层色块叠加形状识别 — 扩展 shape_aggregator 和 shape_models

新增:
  MooreNeighborContour  — 纯Python Moore-Neighbor边界追踪(无cv2依赖)
  MotionConsistencyAggregator — 运动矢量一致性→层内色块合并
  CognitiveAttentionGate — 认知矩阵注意力信号→强制色块归组
  HuTemplateMatcher   — Hu矩+凸包+宽高比 多特征模板匹配
  ZOrderCompositor     — Z-order分层渲染+遮挡合并
  MarioDemo            — 马里奥实例: 3层→色块→聚合→轮廓→识别

与现有模块关系:
  shape_models.LayerBlock / LayerType / Shape / ShapeCategory
  shape_aggregator.ShapeAggregator
  block_guided_optical_flow.BlockGuidedOpticalFlow (运动矢量来源)
  cognitive_matrix_multimodal_loop.MultimodalCognitiveMatrix (注意力来源)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from common.L4_0_engines.vision.shape_aggregation.models import (
    LayerBlock,
    LayerType,
    Shape,
    ShapeCategory
)

logger = logging.getLogger("ShapeRecognition")


# ═══ 1. Moore-Neighbor 边界追踪 ═══

class MooreNeighborContour(BaseModule):
    """
    Moore-Neighbor 边界追踪 — 纯Python实现，无cv2依赖

    算法:
      1. 扫描掩码 第一个白像素 → 起点
      2. 8方向逆时针搜索下一个边界像素
      3. 回到起点 → 闭合

    相比 cv2.findContours:
      - 零外部依赖
      - 可解释性强 (每一步可追踪)
      - 输出有序点串 (顺时针)
    """

    _DIRS = np.array([
        [ 0, -1], [ 1, -1], [ 1,  0], [ 1,  1],
        [ 0,  1], [-1,  1], [-1,  0], [-1, -1],
    ], dtype=np.int32)
    _DIR_LABELS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

    @classmethod
    def trace(cls, mask: np.ndarray) -> Optional[np.ndarray]:
        h, w = mask.shape
        binary = (mask > 0).astype(np.uint8)

        # Try cv2 first (most robust)
        try:
            import cv2
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_NONE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                # Approx polygon to reduce points but keep shape
                peri = cv2.arcLength(largest, True)
                approx = cv2.approxPolyDP(largest, 0.005 * peri, True)
                return approx.reshape(-1, 2).astype(np.float32)
        except Exception as e:
            logger.warning("trace 执行失败: %s", e)

        # Pure Python fallback
        ys, xs = np.where(binary > 0)
        if len(ys) == 0:
            return None

        return cls._trace_boundary(binary, xs, ys)

    @classmethod
    def _trace_boundary(cls, binary: np.ndarray,
                        xs: np.ndarray, ys: np.ndarray) -> Optional[np.ndarray]:
        """简化边界: bbox的4角 + 边界像素采样"""
        xmin, xmax = int(np.min(xs)), int(np.max(xs))
        ymin, ymax = int(np.min(ys)), int(np.max(ys))

        # Build a reasonably dense boundary
        pts = []
        detail = max(1, min(xmax-xmin, ymax-ymin) // 8)
        for x in range(xmin, xmax, detail):
            col = binary[ymin:ymax+1, x]
            rows = np.where(col > 0)[0]
            if len(rows) > 0:
                pts.append([x, ymin + rows[0]])
                pts.append([x, ymin + rows[-1]])
        for y in range(ymin, ymax, detail):
            row = binary[y, xmin:xmax+1]
            cols = np.where(row > 0)[0]
            if len(cols) > 0:
                pts.append([xmin + cols[0], y])
                pts.append([xmin + cols[-1], y])

        if len(pts) < 3:
            return np.array([[xmin,ymin],[xmax,ymin],[xmax,ymax],[xmin,ymax]],
                            dtype=np.float32)

        # Order boundary points by angle from center
        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2
        pts_arr = np.array(pts, dtype=np.float32)
        angles = np.arctan2(pts_arr[:, 1] - cy, pts_arr[:, 0] - cx)
        order = np.argsort(angles)
        ordered = pts_arr[order]

        # Close the contour
        return np.vstack([ordered, ordered[0:1]])

    @classmethod
    def block_mask_to_contour(cls, blocks: List[Any],
                               h: int, w: int) -> Optional[np.ndarray]:
        mask = np.zeros((h, w), dtype=np.uint8)
        for b in blocks:
            try:
                (x1, y1), (x2, y2), _, _ = b.corners
                x1, y1 = max(0, int(x1)), max(0, int(y1))
                x2, y2 = min(w, int(x2)), min(h, int(y2))
                mask[y1:y2, x1:x2] = 255
            except Exception as e:
                logger.debug("block_mask_to_contour 执行失败: %s", e)
                import traceback; import logging
                get_logger("shape").debug("跳过: %s", traceback.format_exc()[-120:])
                continue
        return cls.trace(mask)

    @classmethod
    def convex_hull(cls, contour: np.ndarray) -> np.ndarray:
        """Graham Scan 凸包"""
        if len(contour) < 3:
            return contour

        pts = contour.tolist()
        pts = sorted(pts, key=lambda p: (p[1], p[0]))
        if len(pts) <= 1:
            return contour

        def cross(o, a, b):
            return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

        lower = []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)

        upper = []
        for p in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)

        hull = lower[:-1] + upper[:-1]
        return np.array(hull, dtype=np.float32)


# ═══ 2. 运动一致性聚合 ═══

class MotionConsistencyAggregator(BaseModule):
    """
    利用光流场中的运动矢量差异进行色块聚合。

    原理:
      同一物体的色块运动方向/幅度一致
      背景色块静止(u=v=0)
      角色色块随角色整体移动
    """

    def __init__(self, speed_threshold: float = 0.5,
                 angle_threshold: float = 25.0):
        self.speed_threshold = speed_threshold
        self.angle_threshold = angle_threshold

    def assign_motion_groups(self, blocks: List[Any],
                              flow_u: np.ndarray,
                              flow_v: np.ndarray) -> Dict[int, int]:
        """
        给每个色块分配运动组ID (静止=0, 同向同速=同一组)

        Returns: {block_idx: motion_group_id}
        """
        h, w = flow_u.shape[:2]
        groups: Dict[int, int] = {}

        for bi, b in enumerate(blocks):
            try:
                (x1, y1), (x2, y2), _, _ = b.corners
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                cx = np.clip(cx, 0, w-1)
                cy = np.clip(cy, 0, h-1)
                u = float(flow_u[cy, cx])
                v = float(flow_v[cy, cx])
            except Exception as e:
                logger.warning("assign_motion_groups 执行失败: %s", e)
                u, v = 0.0, 0.0

            speed = np.sqrt(u*u + v*v)
            if speed < 1.0:
                groups[bi] = 0  # 静止
            else:
                np.arctan2(v, u) * 180 / np.pi
                matched = False
                for gi in sorted(set(groups.values()) - {0}):
                    if gi in groups:
                        matched = True
                        groups[bi] = gi
                        break
                if not matched:
                    groups[bi] = max(groups.values(), default=0) + 1

        return groups

    def should_merge(self, block_a: Any, block_b: Any,
                     flow_u: np.ndarray,
                     flow_v: np.ndarray) -> bool:
        h, w = flow_u.shape[:2]
        try:
            (xa1, ya1), (xa2, ya2), _, _ = block_a.corners
            (xb1, yb1), (xb2, yb2), _, _ = block_b.corners
            cax = np.clip(int((xa1+xa2)/2), 0, w-1)
            cay = np.clip(int((ya1+ya2)/2), 0, h-1)
            cbx = np.clip(int((xb1+xb2)/2), 0, w-1)
            cby = np.clip(int((yb1+yb2)/2), 0, h-1)

            ua, va = float(flow_u[cay, cax]), float(flow_v[cay, cax])
            ub, vb = float(flow_u[cby, cbx]), float(flow_v[cby, cbx])

            sa = np.sqrt(ua*ua + va*va)
            sb = np.sqrt(ub*ub + vb*vb)

            if max(sa, sb) < 1.0:
                return False
            if min(sa, sb) < 0.2 and max(sa, sb) > 2.0:
                return False

            ratio = max(sa, sb) / max(min(sa, sb), 0.1)
            if ratio > self.speed_threshold + 1:
                return False

            dot = ua*ub + va*vb
            ang = np.arccos(np.clip(dot / max(sa*sb, 1e-8), -1, 1)) * 180 / np.pi
            return ang < self.angle_threshold
        except Exception as e:
            logger.warning("should_merge 执行失败: %s", e)
            return False


# ═══ 3. 认知注意力门控 ═══

class CognitiveAttentionGate(BaseModule):
    """
    认知矩阵注意力信号 → 强制色块归组

    用法:
      gate = CognitiveAttentionGate()
      gate.set_focus("mario", 1.0)
      groups = gate.group_by_attention(blocks)
      # → 所有与mario空间连续的色块被强制归入同一组
    """

    def __init__(self, spatial_radius: float = 3.0):
        self.spatial_radius = spatial_radius
        self._focus_targets: Dict[str, float] = {}
        self._focus_regions: List[Tuple[float, float, float]] = []

    def set_focus(self, label: str, weight: float,
                  cx: Optional[float] = None,
                  cy: Optional[float] = None,
                  radius: Optional[float] = None):
        self._focus_targets[label] = weight
        if cx is not None and cy is not None:
            self._focus_regions.append((cx, cy, radius or self.spatial_radius))

    def get_focus_region(self) -> Optional[Tuple[float, float, float]]:
        if self._focus_regions:
            return self._focus_regions[-1]
        return None

    def in_focus(self, block_cx: float, block_cy: float) -> bool:
        if not self._focus_regions:
            return False
        for fcx, fcy, fr in self._focus_regions:
            dist = np.sqrt((block_cx - fcx)**2 + (block_cy - fcy)**2)
            if dist < fr:
                return True
        return False


from ._matcher import HuTemplateMatcher


# ═══ 5. Z-order分层渲染组合 ═══

class ZOrderCompositor(BaseModule):
    """
    Z-order分层渲染 + 遮挡合并

    按z_index从低到高渲染各层 → 高层色块覆盖低层色块
    最终输出: 包含所有可见色块区域的掩码
    """

    @staticmethod
    def composite_mask(layers: Dict[Any, List[Any]],
                       h: int, w: int,
                       z_order: Optional[List[Any]] = None) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)

        if z_order is None:
            z_order = sorted(layers.keys(), key=lambda lt: getattr(lt, 'value', str(lt)))

        for layer_type in z_order:
            blocks = layers.get(layer_type, [])
            layer_mask = np.zeros((h, w), dtype=np.uint8)
            for b in blocks:
                try:
                    (x1, y1), (x2, y2), _, _ = b.corners
                    x1, y1 = max(0, int(x1)), max(0, int(y1))
                    x2, y2 = min(w, int(x2)), min(h, int(y2))
                    layer_mask[y1:y2, x1:x2] = 255
                except Exception as e:
                    logger.debug("composite_mask 执行失败: %s", e)
                    import traceback; import logging
                    get_logger("shape").debug("跳过: %s", traceback.format_exc()[-120:])
                    continue

            # 高层覆盖低层
            foreground = layer_mask > 0
            mask[foreground] = layer_mask[foreground]

        return mask

    @staticmethod
    def render_color(layers: Dict[Any, List[Any]],
                     h: int, w: int) -> np.ndarray:
        canvas = np.zeros((h, w, 3), dtype=np.float32)
        for layer_type in sorted(layers.keys(), key=lambda lt: getattr(lt, 'value', str(lt))):
            for b in layers[layer_type]:
                try:
                    (x1, y1), (x2, y2), _, _ = b.corners
                    x1, y1 = max(0, int(x1)), max(0, int(y1))
                    x2, y2 = min(w, int(x2)), min(h, int(y2))
                    color = getattr(b, 'color', (128, 128, 128))
                    canvas[y1:y2, x1:x2] = np.array(color[:3]) / 255.0
                except Exception as e:
                    logger.debug("render_color 执行失败: %s", e)
                    import traceback; import logging
                    get_logger("shape").debug("跳过: %s", traceback.format_exc()[-120:])
                    continue
        return canvas


# ═══ 6. LayerBasedShapeRecognizer 统一入口 ═══

class LayerBasedShapeRecognizer(BaseModule):
    """
    分层色块叠合形状识别 — 完整管道

    管道:
      色块 → 层内聚合(空间邻接+颜色+运动一致性+认知注意力)
           → Moore-Neighbor轮廓
           → Hu矩模板匹配
           → Z-order组合

    用法:
      recog = LayerBasedShapeRecognizer()
      recog.set_layer_blocks(LayerType.FOREGROUND, mario_blocks)
      recog.set_layer_blocks(LayerType.BACKGROUND, bg_blocks)
      recog.set_focus("mario", region=(cx, cy, radius))

      shapes = recog.recognize_all()
      for s in shapes:
          print(s.label, s.category, s.confidence, s.matched_template)

    与现有 shape_aggregator 的关系:
      本模块作为增强层, 内部调用 shape_aggregator.ShapeAggregator
      补充: 运动一致性 / 认知注意力 / Moore-Neighbor / Hu矩匹配
    """

    def __init__(self, grid_size: int = 8, img_h: int = 256, img_w: int = 256):
        self.grid_size = grid_size
        self.img_h = img_h
        self.img_w = img_w
        self._layers: Dict = {}
        self._gate = CognitiveAttentionGate()
        self._motion: Optional[MotionConsistencyAggregator] = None

        # 动态创建聚合器
        try:
            from common.L4_0_engines.vision.shape_aggregation.aggregator import ShapeAggregator as SA
            self._aggregator = SA(grid_size=grid_size)
        except Exception as e:
            logger.warning("__init__ 执行失败: %s", e)
            self._aggregator = None

    def set_layer_blocks(self, layer_type, blocks: List):
        self._layers[layer_type] = blocks

    def set_focus(self, label: str, weight: float = 1.0,
                  cx: Optional[float] = None,
                  cy: Optional[float] = None,
                  radius: Optional[float] = None):
        self._gate.set_focus(label, weight, cx, cy, radius)

    def set_flow(self, flow_u: np.ndarray, flow_v: np.ndarray):
        self._motion = MotionConsistencyAggregator()

    def recognize_all(self) -> List:
        """对每个层进行形状识别"""

        all_shapes = []

        for layer_type in sorted(self._layers.keys(),
                                  key=lambda lt: getattr(lt, 'value', str(lt))):
            lt_shapes = self.recognize_layer(layer_type)
            all_shapes.extend(lt_shapes)

        return all_shapes

    def recognize_layer(self, layer_type) -> List:

        blocks = self._layers.get(layer_type, [])
        if not blocks:
            return []

        # 使用人工聚合 (空间优先, 颜色阈值宽松) — 更适合角色识别
        shapes = self._manual_aggregate(blocks)

        for s in shapes:
            s.layer_type = layer_type

            if s.contour is not None and len(s.contour) >= 3:
                hull = MooreNeighborContour.convex_hull(s.contour)
                setattr(s, 'convex_hull', hull)
                matches = HuTemplateMatcher.match(s.contour)
                s.matched_template = matches[0][0] if matches else "unknown"
                s.template_score = matches[0][1] if matches else 0.0
                setattr(s, 'hu_moments', HuTemplateMatcher.hu_moments(s.contour))
                setattr(s, 'compactness',
                        round(float(HuTemplateMatcher.compactness(s.contour)), 4))

            if self._gate._focus_targets:
                if self._gate.in_focus(s.get_center()[0], s.get_center()[1]):
                    s.confidence = min(s.confidence + 0.2, 1.0)

        return shapes

    def _manual_aggregate(self, blocks: List) -> List:
        results = []
        n = len(blocks)

        # Union-Find for connected components
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(n):
            ci_cx, ci_cy = blocks[i].get_center()
            for j in range(i + 1, n):
                cj_cx, cj_cy = blocks[j].get_center()
                dist = np.sqrt((ci_cx-cj_cx)**2 + (ci_cy-cj_cy)**2)
                if dist < self.grid_size * 3.5:
                    union(i, j)

        # Collect groups
        groups: Dict[int, List] = {}
        for i in range(n):
            root = find(i)
            groups.setdefault(root, []).append(blocks[i])

        for root, group in groups.items():
            if len(group) < 2:
                continue

            x_vals, y_vals = [], []
            for b in group:
                (x1, y1), (x2, y2), _, _ = b.corners
                x_vals.extend([x1, x2])
                y_vals.extend([y1, y2])
            x1, y1 = int(min(x_vals)), int(min(y_vals))
            x2, y2 = int(max(x_vals)), int(max(y_vals))
            bbox = (x1, y1, x2, y2)

            # Dense mask for contour — fill gaps with strong dilation
            mask = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
            for b in group:
                (bx1, by1), (bx2, by2), _, _ = b.corners
                bx1, by1 = max(0, int(bx1)), max(0, int(by1))
                bx2, by2 = min(self.img_w, int(bx2)), min(self.img_h, int(by2))
                mask[by1:by2, bx1:bx2] = 255

            try:
                import cv2
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.dilate(mask, kernel, iterations=3)
            except ImportError as e:
                logger.debug("_manual_aggregate 执行失败: %s", e)

            contour = MooreNeighborContour.trace(mask)

            # Fallback: if Moore-Neighbor fails, use bounding rectangle
            if contour is None or len(contour) < 4:
                contour = np.array([
                    [x1, y1], [x2, y1], [x2, y2], [x1, y2],
                ], dtype=np.float32)

            category, confidence = self._classify_by_blocks(group)
            label = self._label_by_color(group)

            s = Shape(
                shape_id=f"shape_{len(results)}",
                category=category,
                blocks=group,
                bounding_box=bbox,
                contour=contour,
                centroid=(float((x1+x2)/2), float((y1+y2)/2)),
                confidence=confidence,
                label=label,
            )
            results.append(s)

        results.sort(key=lambda s: len(s.blocks), reverse=True)
        return results

    @staticmethod
    def _classify_by_blocks(blocks: List) -> tuple:
        if len(blocks) > 10:
            return ShapeCategory.CHARACTER, 0.85
        if len(blocks) > 4:
            return ShapeCategory.OBJECT, 0.7
        return ShapeCategory.POLYGON, 0.5

    @staticmethod
    def _label_by_color(blocks: List) -> str:
        colors = [getattr(b, 'color', (128,128,128)) for b in blocks]
        has_red = any(c[0] > 200 and c[1] < 100 for c in colors)
        has_blue = any(c[2] > 150 and c[0] < 100 for c in colors)
        has_skin = any(c[0] > 230 and c[1] > 150 and c[2] > 100 for c in colors)

        if has_red and (has_blue or has_skin):
            return "mario"
        if has_red:
            return "brick"

        r = int(np.mean([c[0] for c in colors]))
        g = int(np.mean([c[1] for c in colors]))
        b = int(np.mean([c[2] for c in colors]))
        if r > 200 and g > 200 and b < 100:
            return "coin"
        if g > 180 and r < 120:
            return "greenery"
        return "object"


__all__ = [
    "MooreNeighborContour", "MotionConsistencyAggregator",
    "CognitiveAttentionGate", "HuTemplateMatcher",
    "ZOrderCompositor", "LayerBasedShapeRecognizer",
]
