# -*- coding: utf-8 -*-
"""
多摄像头分屏渲染器 — 模型第一视角呈现多路感知（P502-v10i 分屏显示）
================================================================

订阅多路聚合帧包（camera/rgb/merged，由 MultiCameraFusion 产出），对每路
摄像头做识别（YOLO 复用 CameraEye 检测器）+ 处理理解（亮度/边缘/复杂度/
运动），分屏渲染到虚拟屏画布（模型第一视角）——每路一格的识别/理解标注。

设计约束（项目规则）:
  - 不建独立模块：本组件是视觉感知域扩展（与 camera_eye 同层）
  - 复用现有机制：聚合器帧包（merged）+ VirtualScreen image 原语 + CameraEye
    YOLO 检测器实例（不重复加载模型）
  - 配置驱动（enabled / interval_s 全部可配，system.yaml camera 段）
  - 纯 Python + cv2 渲染（不碰摄像头 native——无并发崩溃面）

布局（1024² 画布，0-999 相对坐标）:
  3 路 → 2×2 三格；4 路 → 2×2 四格；N 路动态网格。
  每格: 贴帧 + 上方标题（CAM{idx} | 识别:label conf | 理解:复杂度 运动 亮度）。
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.types.virtual_screen import DrawCommand

_logger = logging.getLogger(__name__)


def _to_uint8(frame: Any) -> Optional[np.ndarray]:
    """帧归一化：torch.Tensor / float32[0,1] / 任意 shape → uint8 HWC BGR。"""
    if frame is None or not hasattr(frame, "shape") or frame.size == 0:
        return None
    try:
        import torch
        if isinstance(frame, torch.Tensor):
            frame = frame.detach().cpu().numpy()
    except Exception as e:
        _logger.warning("_to_uint8 执行失败: %s", e)
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        if arr.dtype == np.float32 or arr.dtype == np.float64:
            arr = np.clip(arr, 0.0, 1.0) * 255.0
        arr = arr.astype(np.uint8)
    # pool push 预处理输出为 CHW（C,H,W）float32 → 转 HWC（H,W,C）
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[1] > 4:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        import cv2
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        import cv2
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr


def _understand(frame: np.ndarray, prev_frame: Optional[np.ndarray]) -> Dict[str, Any]:
    """轻量理解：亮度/边缘密度/复杂度/运动（零模型开销）。"""
    und: Dict[str, Any] = {
        "brightness": 0.0, "edge_density": 0.0, "complexity": "未知",
        "motion_level": "—", "motion_value": 0.0, "dominant": "#000000",
    }
    try:
        import cv2
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        und["brightness"] = round(float(gray.mean()), 1)
        edges = cv2.Canny(gray, 60, 150)
        ed = round(float(edges.mean() / 255.0), 4)
        und["edge_density"] = ed
        if ed < 0.02:
            und["complexity"] = "简单平面"
        elif ed < 0.06:
            und["complexity"] = "中等纹理"
        elif ed < 0.15:
            und["complexity"] = "复杂场景"
        else:
            und["complexity"] = "极细纹理"
        if prev_frame is not None and prev_frame.shape == frame.shape:
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            mv = float(cv2.absdiff(gray, prev_gray).mean())
            und["motion_value"] = round(mv, 2)
            if mv < 2:
                und["motion_level"] = "静止"
            elif mv < 8:
                und["motion_level"] = "低"
            elif mv < 25:
                und["motion_level"] = "中"
            else:
                und["motion_level"] = "高"
        mean_bgr = frame.mean(axis=(0, 1)).astype(int)
        r, g, b = int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0])
        und["dominant"] = f"#{r:02x}{g:02x}{b:02x}"
    except Exception as e:
        _logger.warning("_understand 执行失败: %s", e)
    return und


def _layout(count: int) -> List[tuple]:
    """分屏布局（0-999 相对坐标）：N 路 → 2×2 网格。"""
    cells = []
    if count <= 1:
        cells = [(20, 40, 960, 940)]
    elif count <= 4:
        half = 470
        positions = [
            (20, 40), (510, 40), (20, 510), (510, 510),
        ]
        cells = [(x, y, half, half) for x, y in positions[:count]]
    else:
        import math
        cols = int(math.ceil(math.sqrt(count)))
        rows = int(math.ceil(count / cols))
        cw = 960 // cols
        ch = 900 // rows
        for i in range(count):
            r, c = divmod(i, cols)
            cells.append((20 + c * cw, 40 + r * ch, cw - 20, ch - 20))
    return cells


class MultiCameraView:
    """多摄像头分屏渲染器（模型第一视角——识别/理解分屏显示）。"""

    def __init__(
        self,
        interval_s: float = 2.0,
        min_quality: float = 0.6,
        enable_detection: bool = True,
    ) -> None:
        self._interval_s = interval_s
        self._min_quality = min_quality
        self._enable_detection = enable_detection
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_bundle: Optional[Dict[str, Any]] = None
        self._prev_frames: Dict[str, np.ndarray] = {}
        self._sub_id = "multi_camera_view"
        self._detector = None
        self._detector_ready = False
        self._stats = {"renders": 0, "frames": 0, "detections": 0, "errors": 0}

    # ── 生命周期 ──

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        # 复用 CameraEye 检测器实例（不重复加载模型——YOLO 全局加载锁已在 CameraEye）
        if self._enable_detection:
            try:
                from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
                self._detector = getattr(CAMERA_EYE, "_detector", None)
                self._detector_ready = bool(
                    self._detector is not None and getattr(CAMERA_EYE, "_detector_ready", False))
            except Exception as e:  # noqa: BLE001
                _logger.warning("[MultiCameraView] 检测器引用失败(降级纯理解): %s", e)
                self._detector_ready = False
        # 订阅聚合帧包
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
                UnifiedSensorPool)
            UnifiedSensorPool.get_instance().subscribe(
                "camera/rgb/merged", self._sub_id, self._on_bundle)
            _logger.info("[MultiCameraView] 已订阅 camera/rgb/merged（分屏渲染间隔 %.1fs）",
                         self._interval_s)
        except Exception as e:  # noqa: BLE001
            _logger.warning("[MultiCameraView] 订阅 merged 失败: %s", e)
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="multi-camera-view")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
                UnifiedSensorPool)
            UnifiedSensorPool.get_instance().unsubscribe(
                "camera/rgb/merged", self._sub_id)
        except Exception as e:
            _logger.warning("stop 执行失败: %s", e)

    def _on_bundle(self, sensor_frame) -> None:
        if not self._running:
            return
        try:
            payload = sensor_frame.data
            if isinstance(payload, dict) and payload.get("frames"):
                with self._lock:
                    self._latest_bundle = payload
        except Exception as e:
            _logger.warning("_on_bundle 执行失败: %s", e)

    # ── 渲染循环 ──

    def _loop(self) -> None:
        while self._running:
            try:
                self._render_once()
            except Exception as e:  # noqa: BLE001 — L8 单次渲染失败不阻断
                self._stats["errors"] += 1
                _logger.debug("[MultiCameraView] 渲染: %s", e)
            time.sleep(self._interval_s)

    def _render_once(self) -> None:
        with self._lock:
            bundle = self._latest_bundle
        if not bundle:
            # 诊断：长时间无帧包（聚合器未推送/回调未触发）
            if self._stats["errors"] == 0 and self._stats["renders"] == 0:
                self._stats["errors"] += 1
                _logger.info("[MultiCameraView] 无 merged 帧包（等待聚合推送）")
            return
        frames = bundle.get("frames", {})
        if not frames:
            return
        vs = self._get_virtual_screen()
        if vs is None:
            # 诊断：虚拟屏不可用（STATE 降级/未装配）
            if self._stats["errors"] == 0:
                self._stats["errors"] += 1
                _logger.info("[MultiCameraView] 虚拟屏不可用（分屏渲染等待画布装配）")
            return
        cells = _layout(len(frames))
        for (idx_str, cell) in zip(sorted(frames.keys()), cells):
            try:
                self._render_cell(vs, idx_str, frames[idx_str], cell)
            except Exception as e:  # noqa: BLE001
                _logger.debug("[MultiCameraView] 格 %s: %s", idx_str, e)
        self._stats["renders"] += 1
        if self._stats["renders"] % 15 == 0:
            _logger.info("[MultiCameraView] 渲染 stats: %s", self._stats)

    def _render_cell(self, vs, idx_str: str, fdata: Dict[str, Any], cell: tuple) -> None:
        frame = _to_uint8(fdata.get("data"))
        if frame is None:
            return
        x, y, w, h = cell
        # 识别（复用 CameraEye 检测器——串行推理）
        dets = []
        if self._detector_ready and self._detector is not None:
            try:
                dets = self._detector.detect(frame)
                self._stats["detections"] += len(dets)
            except Exception as e:
                _logger.warning("_render_cell 执行失败: %s", e)
                dets = []
        # 理解（跨帧运动——缓存上一渲染帧）
        und = _understand(frame, self._prev_frames.get(idx_str))
        self._prev_frames[idx_str] = frame
        # 贴帧（image 原语）
        vs.execute(DrawCommand("image", {
            "image": frame, "x": x, "y": y, "width": w, "height": h}))
        # 标题（识别 + 理解）
        if dets:
            top = sorted(dets, key=lambda d: getattr(d, "confidence", 0), reverse=True)[0]
            label = getattr(top, "label", "object")
            conf = float(getattr(top, "confidence", 0))
            title = f"CAM{idx_str} | 识别:{label} {conf:.0%}"
        else:
            title = f"CAM{idx_str} | 识别:无目标"
        vs.execute(DrawCommand("text", {
            "x": x, "y": max(0, y - 28), "text": title,
            "color": [0, 255, 120], "size": 0.8}))
        und_text = f"理解:{und['complexity']} 运动:{und['motion_level']} 亮度:{und['brightness']:.0f} 色:{und['dominant']}"
        vs.execute(DrawCommand("text", {
            "x": x, "y": y, "text": und_text, "color": [120, 170, 255], "size": 0.5}))

    @staticmethod
    def _get_virtual_screen():
        # 第一优先：dashboard STATE 画布（前端 /api/screen/snapshot 展示的）
        try:
            from common.L4_0_engines.api.core_modules.stream_server_core import STATE
            vs = STATE.get("virtual_screen")
            # 仅接受真实画布（可 execute 绘图；SimpleNamespace 降级兜底不可用）
            if vs is not None and hasattr(vs, "execute"):
                return vs
        except Exception as e:
            _logger.warning("_get_virtual_screen 执行失败: %s", e)
        try:
            from common.L5_0_core.cognitive.loop.processor import _get_virtual_screen
            vs = _get_virtual_screen()
            if vs is not None and hasattr(vs, "execute"):
                return vs
        except Exception as e:
            _logger.warning("_get_virtual_screen 执行失败: %s", e)
        try:
            from common.L4_1_models.transformer.reflection.closed.loop import _get_virtual_screen
            vs = _get_virtual_screen()
            if vs is not None and hasattr(vs, "execute"):
                return vs
        except Exception as e:
            _logger.warning("_get_virtual_screen 执行失败: %s", e)
        return None

    # ── 观测 ──

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "detector_ready": self._detector_ready,
                **dict(self._stats),
            }


__all__ = ["MultiCameraView"]
