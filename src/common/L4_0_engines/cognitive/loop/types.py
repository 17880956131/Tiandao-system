# -*- coding: utf-8 -*-
# Extracted from cognitive_loop.py
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from collections import deque
import numpy as np
import threading
import time

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.virtual_screen import ScreenPixel, DrawCommand
import logging
_logger = logging.getLogger(__name__)


class VirtualScreen(BaseModule):
    """虚拟屏幕 — 所有模型操作的唯一输出通道

    原则: 模型不能"直接生成"结果 — 必须通过虚拟屏"画"出来
    画图 → 虚拟屏显示 → 外部感知 → 反馈 → 修正

    OpenAutoGLM 映射:
      - screen → 1024×1024 RGB画布
      - 坐标系统 → 0-999 相对坐标
      - 操作类型 → 13种 ActionType
    """

    WIDTH = 1024
    HEIGHT = 1024
    COORD_SCALE = 999  # OpenAutoGLM: 相对坐标 0-999

    def __init__(self):
        self._canvas = np.zeros((self.HEIGHT, self.WIDTH, 3), dtype=np.uint8)
        self._command_history = deque(maxlen=1000)
        self._state_hash: str = ""
        self._last_action: str = "init"
        self._cursor_x: int = 512
        self._cursor_y: int = 512
        self._lock = threading.Lock()

    def execute(self, command: DrawCommand) -> Dict[str, Any]:
        """虚拟屏执行画图命令 — 唯有通过此通道才能产生输出

        Returns: {canvas_diff, state_hash, visual_feedback}
        """
        with self._lock:
            prev_hash = self._hash_canvas()

            if command.action_type == "tap":
                self._draw_tap(command.params)
            elif command.action_type == "swipe":
                self._draw_swipe(command.params)
            elif command.action_type == "draw":
                self._draw_stroke(command.params)
            elif command.action_type == "text":
                self._draw_text(command.params)
            elif command.action_type == "image":
                self._draw_image(command.params)
            elif command.action_type == "erase":
                self._erase_region(command.params)
            elif command.action_type == "move":
                self._move_to(command.params)

            command.timestamp = time.time()
            command.sequence_id = len(self._command_history)
            self._command_history.append(command)
            self._last_action = command.action_type
            self._state_hash = self._hash_canvas()

            return {
                "action": command.action_type,
                "sequence_id": command.sequence_id,
                "state_hash": self._state_hash[:12],
                "canvas_changed": prev_hash != self._state_hash,
                "canvas_summary": self._canvas_summary(),
            }

    def snapshot(self) -> np.ndarray:
        with self._lock:
            return self._canvas.copy()

    def get_last_n_commands(self, n: int = 10) -> List[DrawCommand]:
        return self._command_history[-n:]

    # ── 画图原语 ──

    def _draw_tap(self, params: dict):
        """单点: 画一个圆形笔触"""
        x = self._to_pixel(params.get("x", 500))
        y = self._to_pixel(params.get("y", 500))
        color = params.get("color", [255, 0, 0])
        radius = params.get("radius", 5)
        rr, cc = self._circle(y, x, radius)
        valid = (rr >= 0) & (rr < self.HEIGHT) & (cc >= 0) & (cc < self.WIDTH)
        self._canvas[rr[valid], cc[valid]] = color[:3]

    def _draw_swipe(self, params: dict):
        """画线: 从(x1,y1)画到(x2,y2)"""
        x1 = self._to_pixel(params.get("x1", 100))
        y1 = self._to_pixel(params.get("y1", 500))
        x2 = self._to_pixel(params.get("x2", 900))
        y2 = self._to_pixel(params.get("y2", 500))
        color = params.get("color", [255, 0, 0])
        width = params.get("width", 2)

        length = max(abs(x2 - x1), abs(y2 - y1), 1)
        for i in range(length + 1):
            t = i / length
            cx = int(x1 + (x2 - x1) * t)
            cy = int(y1 + (y2 - y1) * t)
            rr, cc = self._circle(cy, cx, width)
            valid = (rr >= 0) & (rr < self.HEIGHT) & (cc >= 0) & (cc < self.WIDTH)
            self._canvas[rr[valid], cc[valid]] = color[:3]

    def _draw_stroke(self, params: dict):
        """连续笔触: 多点贝塞尔曲线"""
        points = params.get("points", [(500, 500)])
        color = params.get("color", [255, 0, 0])
        width = params.get("width", 2)

        for i in range(len(points) - 1):
            x1 = self._to_pixel(points[i][0])
            y1 = self._to_pixel(points[i][1])
            x2 = self._to_pixel(points[i + 1][0])
            y2 = self._to_pixel(points[i + 1][1])
            seg_len = max(abs(x2 - x1), abs(y2 - y1), 1)
            for j in range(seg_len + 1):
                t = j / seg_len
                cx = int(x1 + (x2 - x1) * t)
                cy = int(y1 + (y2 - y1) * t)
                rr, cc = self._circle(cy, cx, width)
                valid = (rr >= 0) & (rr < self.HEIGHT) & (cc >= 0) & (cc < self.WIDTH)
                self._canvas[rr[valid], cc[valid]] = color[:3]

    def _draw_text(self, params: dict):
        text = params.get("text", "")
        if not text:
            return
        x = self._to_pixel(params.get("x", 512))
        y = self._to_pixel(params.get("y", 512))
        color = params.get("color", [0, 255, 0])
        size = float(params.get("size", 1.0))
        try:
            import cv2
            font_scale = max(0.5, size * 1.5)
            thickness = max(1, int(size * 2))
            cv2.putText(self._canvas, text[:80], (int(x), int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        tuple(int(c) for c in color[:3]), thickness, cv2.LINE_AA)
        except Exception as e:
            _logger.warning("_draw_text 执行失败: %s", e)

    def _erase_region(self, params: dict):
        cx = self._to_pixel(params.get("x", 512))
        cy = self._to_pixel(params.get("y", 512))
        radius = max(1, params.get("radius", 20))
        rr, cc = self._circle(cy, cx, radius)
        valid = (rr >= 0) & (rr < self.HEIGHT) & (cc >= 0) & (cc < self.WIDTH)
        self._canvas[rr[valid], cc[valid]] = [0, 0, 0]

    def _draw_image(self, params: dict):
        """贴帧原语（P502-v10i 多摄像头分屏）：把图像贴到画布相对坐标区域。

        params:
          image: np.ndarray（HWC 或 HW；uint8 或 float）
          x, y: 区域左上角（0-999 相对坐标）
          width, height: 区域尺寸（0-999 相对坐标）
        """
        img = params.get("image")
        if img is None or not hasattr(img, "shape") or img.size == 0:
            return
        x = self._to_pixel(params.get("x", 100))
        y = self._to_pixel(params.get("y", 100))
        w = max(1, self._to_pixel(params.get("width", 300)))
        h = max(1, self._to_pixel(params.get("height", 300)))
        try:
            import cv2
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            resized = cv2.resize(img, (w, h))
            x1 = max(0, min(x, self.WIDTH - 1))
            y1 = max(0, min(y, self.HEIGHT - 1))
            x2 = min(x1 + w, self.WIDTH)
            y2 = min(y1 + h, self.HEIGHT)
            if x2 > x1 and y2 > y1:
                self._canvas[y1:y2, x1:x2] = resized[:(y2 - y1), :(x2 - x1)]
        except Exception as e:
            _logger.warning("_draw_image 执行失败: %s", e)

    def _move_to(self, params: dict):
        self._cursor_x = self._to_pixel(params.get("x", 512))
        self._cursor_y = self._to_pixel(params.get("y", 512))

    @staticmethod
    def _circle(cy, cx, r):
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        mask = xx * xx + yy * yy <= r * r
        return (cy + yy[mask]).astype(int), (cx + xx[mask]).astype(int)

    def _to_pixel(self, coord: int) -> int:
        """OpenAutoGLM: 0-999 相对坐标 → 实际像素"""
        return int(coord / self.COORD_SCALE * self.WIDTH)

    def _hash_canvas(self) -> str:
        import hashlib
        return hashlib.md5(self._canvas.tobytes()).hexdigest()

    def _canvas_summary(self) -> dict:
        mean_rgb = self._canvas.mean(axis=(0, 1))
        non_zero = float(np.mean(self._canvas.max(axis=2) > 0))
        return {
            "mean_rgb": [round(v, 1) for v in mean_rgb],
            "fill_ratio": round(non_zero, 3),
            "last_action": self._last_action,
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "commands": len(self._command_history),
            "canvas_fill": round(float(np.mean(self._canvas.max(axis=2) > 0)), 3),
            "resolution": f"{self.WIDTH}×{self.HEIGHT}",
        }


