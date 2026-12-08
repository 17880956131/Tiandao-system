# -*- coding: utf-8 -*-
"""
标注渲染器 — 对标 Supervision sv.BoxAnnotator/sv.TraceAnnotator
================================================================

对标 Supervision (Roboflow) 的标注渲染:

  sv.BoxAnnotator:    检测框绘制 (自定义颜色/线宽/标签)
  sv.TraceAnnotator:  轨迹线绘制 (追踪路径可视化)
  sv.LabelAnnotator:  标签文字渲染
  sv.MaskAnnotator:   分割掩码叠加 (可选)

  Tiandao NumPy 实现:
    - 纯 NumPy 像素操作 (无 OpenCV 依赖)
    - 框/轨迹/标签三种 Annotator
    - 颜色映射: class_id → HSV → RGB
    - 支持透明度叠加
    - 对标 HUD: 在虚拟屏上叠加标注

用法:
  renderer = AnnotationRenderer()
  annotated = renderer.annotate(frame, detections)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ColorMapper(BaseModule):
    """HSV 颜色映射 — class_id → 稳定的 (R, G, B)"""

    _PALETTE = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
        (0, 128, 255), (128, 0, 255), (255, 0, 128), (0, 255, 128),
        (128, 128, 255), (255, 128, 128), (128, 255, 128), (255, 255, 128),
    ]

    def __init__(self):
        self._custom: Dict[int, Tuple[int, int, int]] = {}

    def get(self, class_id: int) -> Tuple[int, int, int]:
        if class_id in self._custom:
            return self._custom[class_id]
        return self._PALETTE[class_id % len(self._PALETTE)]

    def set(self, class_id: int, color: Tuple[int, int, int]):
        self._custom[class_id] = color


class BoxAnnotator(BaseModule):
    """检测框标注 — 对标 sv.BoxAnnotator"""

    def __init__(self, thickness: int = 2,
                  color: Tuple[int, int, int] = None,
                  color_by_class: bool = True):
        self.thickness = thickness
        self.color = color or (0, 255, 0)
        self.color_by_class = color_by_class
        self._mapper = ColorMapper()

    def annotate(self, scene: np.ndarray,
                  detections) -> np.ndarray:
        """在画面上绘制检测框

        Args:
            scene: (H, W, 3) uint8 图像
            detections: Detections 对象

        Returns:
            annotated: (H, W, 3) uint8
        """
        img = scene.copy()
        h, w = img.shape[:2]

        for i in range(len(detections)):
            x1, y1, x2, y2 = detections.xyxy[i].astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            cid = int(detections.class_id[i])
            clr = self._mapper.get(cid) if self.color_by_class else self.color

            for t in range(self.thickness):
                img[y1 + t, x1:x2 + 1] = clr
                img[y2 - t, x1:x2 + 1] = clr
                img[y1:y2 + 1, x1 + t] = clr
                img[y1:y2 + 1, x2 - t] = clr

        return img


class TraceAnnotator(BaseModule):
    """轨迹线标注 — 对标 sv.TraceAnnotator"""

    def __init__(self, trace_length: int = 30,
                  thickness: int = 2):
        self.trace_length = trace_length
        self.thickness = thickness
        self._mapper = ColorMapper()
        self._traces: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    def annotate(self, scene: np.ndarray,
                  detections) -> np.ndarray:
        """绘制追踪轨迹

        Args:
            scene: (H, W, 3) uint8
            detections: Detections 对象 (需含 tracker_id)
        """
        img = scene.copy()

        if detections.tracker_id is None:
            return img

        for i in range(len(detections)):
            tid = int(detections.tracker_id[i])
            if tid < 0:
                continue

            cx = int(detections.center[i, 0])
            cy = int(detections.center[i, 1])
            cid = int(detections.class_id[i])
            clr = self._mapper.get(cid)

            self._traces[tid].append((cx, cy))
            if len(self._traces[tid]) > self.trace_length:
                self._traces[tid] = self._traces[tid][-self.trace_length:]

            points = self._traces[tid]
            if len(points) < 2:
                continue

            for p in range(1, len(points)):
                alpha = p / max(len(points), 1)
                px1, py1 = points[p - 1]
                px2, py2 = points[p]
                faded = tuple(int(c * alpha) for c in clr)
                self._draw_line(img, px1, py1, px2, py2, faded, self.thickness)

        return img

    def reset(self):
        self._traces.clear()

    @staticmethod
    def _draw_line(img: np.ndarray, x1: int, y1: int,
                    x2: int, y2: int, color: Tuple[int, int, int],
                    thickness: int = 1):
        h, w = img.shape[:2]
        x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
        x2, y2 = max(0, min(x2, w - 1)), max(0, min(y2, h - 1))

        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy

        while True:
            for t in range(-thickness // 2, thickness // 2 + 1):
                py = max(0, min(h - 1, y1 + t))
                img[py, x1] = color

            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy


class LabelAnnotator(BaseModule):
    """标签文字标注 — 对标 sv.LabelAnnotator"""

    _FONT = {
        "A": [[1, 1, 1], [1, 0, 1], [1, 1, 1], [1, 0, 1], [1, 0, 1]],
        "0": [[1, 1, 1], [1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 1, 1]],
        "1": [[0, 1, 0], [1, 1, 0], [0, 1, 0], [0, 1, 0], [1, 1, 1]],
        "2": [[1, 1, 1], [0, 0, 1], [1, 1, 1], [1, 0, 0], [1, 1, 1]],
        "3": [[1, 1, 1], [0, 0, 1], [1, 1, 1], [0, 0, 1], [1, 1, 1]],
        "4": [[1, 0, 1], [1, 0, 1], [1, 1, 1], [0, 0, 1], [0, 0, 1]],
        "5": [[1, 1, 1], [1, 0, 0], [1, 1, 1], [0, 0, 1], [1, 1, 1]],
        "6": [[1, 1, 1], [1, 0, 0], [1, 1, 1], [1, 0, 1], [1, 1, 1]],
        "7": [[1, 1, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]],
        "8": [[1, 1, 1], [1, 0, 1], [1, 1, 1], [1, 0, 1], [1, 1, 1]],
        "9": [[1, 1, 1], [1, 0, 1], [1, 1, 1], [0, 0, 1], [1, 1, 1]],
        " ": [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        ".": [[0], [0], [0], [0], [1]],
        ":": [[0], [1], [0], [1], [0]],
        "%": [[1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 0, 1]],
    }

    def __init__(self, scale: int = 1, thickness: int = 1,
                  text_color: Tuple[int, int, int] = (255, 255, 255),
                  bg_color: Tuple[int, int, int] = None):
        self.scale = scale
        self.thickness = thickness
        self.text_color = text_color
        self.bg_color = bg_color

    def annotate(self, scene: np.ndarray,
                  detections) -> np.ndarray:
        """在检测框上方绘制标签

        Args:
            scene: (H, W, 3) uint8
            detections: Detections 对象
        """
        img = scene.copy()
        h, w = img.shape[:2]
        mapper = ColorMapper()

        for i in range(len(detections)):
            x1, y1 = int(detections.xyxy[i, 0]), int(detections.xyxy[i, 1])
            cid = int(detections.class_id[i])
            conf = detections.confidence[i]
            tid = detections.tracker_id[i] if detections.tracker_id is not None else -1

            parts = []
            if detections.class_name is not None:
                parts.append(str(detections.class_name[i]))
            else:
                parts.append(f"cls_{cid}")
            parts.append(f"{conf:.2f}")
            if tid >= 0:
                parts.append(f"ID:{tid}")

            text = " ".join(parts)
            self._put_text(img, text, x1, max(0, y1 - 8 * self.scale),
                            self.text_color, mapper.get(cid))

        return img

    def _put_text(self, img: np.ndarray, text: str,
                   x: int, y: int,
                   color: Tuple[int, int, int],
                   bg: Tuple[int, int, int] = None):
        h, w = img.shape[:2]
        cx = x
        for ch in text.upper():
            glyph = self._FONT.get(ch, self._FONT.get(" ", [[0]]))
            gh = len(glyph)
            gw = len(glyph[0]) if gh > 0 else 0

            for gy in range(gh):
                for gx in range(gw):
                    if glyph[gy][gx]:
                        for s in range(self.scale):
                            for sx in range(self.scale):
                                py = y + gy * self.scale + s
                                px = cx + gx * self.scale + sx
                                if 0 <= py < h and 0 <= px < w:
                                    img[py, px] = color
                    elif bg:
                        for s in range(self.scale):
                            for sx in range(self.scale):
                                py = y + gy * self.scale + s
                                px = cx + gx * self.scale + sx
                                if 0 <= py < h and 0 <= px < w:
                                    img[py, px] = bg
            cx += (gw + 1) * self.scale


class AnnotationRenderer(BaseModule):
    """统一标注渲染器 — 对标 Supervision 的多 Annotator 组合

    将 BoxAnnotator + TraceAnnotator + LabelAnnotator 组合为统一接口。
    """

    def __init__(self, thickness: int = 2, trace_length: int = 30,
                  show_boxes: bool = True, show_traces: bool = True,
                  show_labels: bool = True, label_scale: int = 1):
        self._box = BoxAnnotator(thickness=thickness) if show_boxes else None
        self._trace = TraceAnnotator(trace_length=trace_length) if show_traces else None
        self._label = LabelAnnotator(scale=label_scale) if show_labels else None
        self._render_count = 0

    def annotate(self, scene: np.ndarray,
                  detections) -> np.ndarray:
        """统一的标注渲染

        Args:
            scene: (H, W, 3) uint8
            detections: Detections 对象

        Returns:
            annotated: (H, W, 3) uint8
        """
        self._render_count += 1
        img = scene.copy()

        if detections is None or len(detections) == 0:
            return img

        if self._trace is not None:
            img = self._trace.annotate(img, detections)

        if self._box is not None:
            img = self._box.annotate(img, detections)

        if self._label is not None:
            img = self._label.annotate(img, detections)

        return img

    def render_hud_overlay(self, scene: np.ndarray,
                            detections,
                            stats: Dict = None) -> np.ndarray:
        """在画面上叠加 HUD 信息 (FPS/计数/模式)

        Args:
            scene: 图像
            detections: Detections
            stats: {"fps": 25.0, "tracked": 5, "inside_zones": 3, ...}
        """
        img = self.annotate(scene, detections)
        h, w = img.shape[:2]

        if stats is None:
            return img

        # 左上角 HUD
        lines = []
        if "fps" in stats:
            lines.append(f"FPS: {stats['fps']:.1f}")
        if "tracked" in stats:
            lines.append(f"Tracked: {stats['tracked']}")
        if "inside_zones" in stats:
            lines.append(f"In Zone: {stats['inside_zones']}")
        if "attention_mode" in stats:
            lines.append(f"Mode: {stats['attention_mode']}")

        y0 = 10
        for i, line in enumerate(lines):
            self._label._put_text(
                img, line, 10, y0 + i * 14,
                (255, 255, 255), (0, 0, 0),
            )

        return img

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "render_count": self._render_count,
            "has_box": self._box is not None,
            "has_trace": self._trace is not None,
            "has_label": self._label is not None,
        }


__all__ = [
    "AnnotationRenderer", "BoxAnnotator", "TraceAnnotator",
    "LabelAnnotator", "ColorMapper",
]
