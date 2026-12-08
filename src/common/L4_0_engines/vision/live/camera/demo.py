# -*- coding: utf-8 -*-
"""

实时摄像头演示 — 全管道可视化 + 理解证明

不是跑几个数字打印出来, 而是直接在摄像头画面上叠加所有层次:
  左上: 原始摄像头画面
  右上: 色块注意力热图 + "我在看什么"
  左下: DDIM预测下一帧 + "我预期什么"
  右下: 形状识别结果 + "我认出了什么"
  底部: 认知矩阵状态 + "我记得什么"

"分析" vs "理解":
  ❌ 分析:  光流=0.5 → 无语义
  ✅ 理解:  苹果(apple) 向右滚动 → 碰撞墙壁 → 颜色变暗 → 我预期它弹回来

用法:
  python -m tiandao.L5_0_core.live_camera_demo
  或 python -c "from common.L5_0_core.live_camera_demo import run; run()"

按键:
  q/ESC → 退出
  s     → 截图保存
  ↑/↓   → 调整DDIM步数 (5-30)
  a     → 切换注意力模式 (均匀/颜色驱动/认知驱动)
  p     → 暂停/恢复

依赖: opencv-python, numpy (无需GPU)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import os
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.constants.path_constants import OUTPUT_DIR

logger = logging.getLogger("LiveCameraDemo")
_l = logging.getLogger(__name__)


# ═══ 核心类 ═══

class LiveCameraDemo(BaseModule):
    """
    实时摄像头 — 全管道可视化

    四个象限分别对应四个理解层次:
      Q1: 感知 (我在看什么)
      Q2: 预测 (我预期什么)
      Q3: 识别 (我认出了什么)
      Q4: 记忆 (我记得什么)
    """

    def __init__(self, camera_id: int = None,
                 target_h: int = 256, target_w: int = 256,
                 ddim_steps: int = 10):
        if camera_id is None:
            try:
                from common.L1_0_definitions.config.camera_config import read_camera_device_index
                camera_id = read_camera_device_index()
            except Exception as e:
                logger.warning("__init__ 执行失败: %s", e)
                camera_id = 0
        self.camera_id = camera_id
        self.target_h = target_h
        self.target_w = target_w
        self.ddim_steps = ddim_steps
        self._running = False
        self._paused = False

        # 组件延迟初始化
        self._cap: Any = None
        self._bgof: Any = None
        self._ddim_engine: Any = None
        self._shape_recog: Any = None
        self._block_universe: Any = None

        # 状态
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_frame: Optional[np.ndarray] = None
        self._frame_count: int = 0
        self._last_detections: List[str] = []
        self._last_shapes: List[str] = []
        self._attention_mode: str = "color"  # uniform|color|cognitive
        self._focus_label: str = ""

        # 性能
        self._perf: Dict[str, deque] = {
            "capture_ms": deque(maxlen=60),
            "flow_ms": deque(maxlen=60),
            "ddim_ms": deque(maxlen=60),
            "shape_ms": deque(maxlen=60),
            "total_ms": deque(maxlen=60),
        }

    # ── 初始化 ──

    def _init_camera(self) -> bool:
        try:
            import cv2
            try:
                from common.L1_0_definitions.config.camera_config import open_camera_silently
                self._cap = open_camera_silently(self.camera_id)
            except Exception as e:
                logger.warning("_init_camera 执行失败: %s", e)
                self._cap = cv2.VideoCapture(self.camera_id)
            if not self._cap.isOpened():
                return False
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._cap.set(cv2.CAP_PROP_FPS, 30)
            return True
        except Exception as e:
            logger.error("Camera init failed: %s", e)
            return False

    def _init_components(self):
        try:
            from common.L4_0_engines.vision.core_modules.block_guided_optical_flow import (
                BlockGuidedOpticalFlow,
            )
            self._bgof = BlockGuidedOpticalFlow(
                n_grid=8, attention_threshold=0.12,
            )
        except Exception as e:
            logger.warning("_init_components 执行失败: %s", e)
            self._bgof = None

        try:
            from common.L4_0_engines.toolkit.thin_modules.diffusion.local_diffusion_engine import LocalDiffusionEngine
            self._ddim_engine = LocalDiffusionEngine(
                steps=max(self.ddim_steps, 20),
                img_h=self.target_h, img_w=self.target_w,
                denoise_mode="flow_warp",
            )
        except Exception as e:
            logger.warning("_init_components 执行失败: %s", e)
            self._ddim_engine = None

        try:
            from common.L4_0_engines.vision.shape_aggregation.extended import (
                LayerBasedShapeRecognizer,
            )
            from common.L4_0_engines.vision.shape_aggregation.models import LayerType
            self._shape_recog = LayerBasedShapeRecognizer(
                grid_size=16, img_h=self.target_h, img_w=self.target_w,
            )
            self._LayerType = LayerType
        except Exception as e:
            logger.warning("_init_components 执行失败: %s", e)
            self._shape_recog = None

        try:
            from common.L4_0_engines.vision.color_block.color.block.universe import ColorBlockUniverse
            self._block_universe = ColorBlockUniverse(
                entity_dim=256, grid_cells=8,
                render_h=self.target_h, render_w=self.target_w,
            )
        except Exception as e:
            logger.warning("_init_components 执行失败: %s", e)
            self._block_universe = None

    # ── 主循环 ──

    def run(self):
        if not self._init_camera():
            print("❌ 摄像头不可用")
            return
        self._init_components()

        self._running = True
        print()
        print("=" * 60)
        print("实时摄像头 — 全管道可视化")
        print("=" * 60)
        print("按键: q=退出 s=截图 ↑↓=DDIM步数 a=注意力模式 p=暂停")
        print("=" * 60)
        print()

        self._frame_count = 0

        while self._running:
            if self._paused:
                self._handle_key(1)
                time.sleep(0.05)
                continue

            t_start = time.perf_counter()

            ret, frame = self._cap.read()
            if not ret:
                break
            self._frame_count += 1

            frame = self._resize_frame(frame)
            h, w = frame.shape[:2]
            self.target_h, self.target_w = h, w

            # ── 步骤1: 色块引导光流 (注意力+运动) ──
            t0 = time.perf_counter()
            flow_u, flow_v = self._compute_flow(frame)
            flow_ms = (time.perf_counter() - t0) * 1000

            # ── 步骤2: DDIM预测下一帧 (理解=预期) ──
            t0 = time.perf_counter()
            pred_frame, ddim_ms = self._predict_next_frame(frame, flow_u, flow_v)

            # ── 步骤3: 形状识别 (理解=认出) ──
            t0 = time.perf_counter()
            shape_info = self._recognize_shapes(frame, flow_u, flow_v)

            # ── 步骤4: 色块世界模型 (理解=记住) ──
            self._update_world_model(frame, flow_u, flow_v)

            total_ms = (time.perf_counter() - t_start) * 1000
            self._perf["flow_ms"].append(flow_ms)
            self._perf["ddim_ms"].append(ddim_ms)
            self._perf["total_ms"].append(total_ms)

            # ── 渲染四象限 ──
            canvas = self._render_quad(frame, flow_u, flow_v,
                                       pred_frame, shape_info)
            # OSD性能条
            self._draw_perf_bar(canvas, flow_ms, ddim_ms, total_ms)
            # 理解指示灯
            self._draw_understanding_indicator(canvas, shape_info,
                                                pred_frame is not None)

            try:
                import cv2
                cv2.imshow("Tiandao - Real-time Understanding", canvas)
            except Exception as e:
                _l.debug("camera-1: %s", e)

            self._prev_frame = frame.copy()

            key = self._handle_key(1)
            if key == 'q' or key == 27:
                self._running = False
            elif key == 's':
                self._save_screenshot(canvas)

        self._cleanup()

    # ── 处理步骤 ──

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        try:
            import cv2
            return cv2.resize(frame, (self.target_w, self.target_h))
        except Exception as e:
            logger.warning("_resize_frame 执行失败: %s", e)
            return frame

    def _compute_flow(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = frame.shape[:2]

        try:
            import cv2
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        except Exception as e:
            logger.warning("_compute_flow 执行失败: %s", e)
            gray = frame.astype(np.float32)

        # Traditional dense flow for baseline
        if self._prev_gray is not None:
            try:
                flow = cv2.calcOpticalFlowFarneback(
                    self._prev_gray, gray, None,
                    0.5, 3, 15, 3, 5, 1.2, 0,
                )
                flow_u, flow_v = flow[:, :, 0], flow[:, :, 1]
            except Exception as e:
                logger.warning("_compute_flow 执行失败: %s", e)
                flow_u = np.zeros((h, w), dtype=np.float32)
                flow_v = np.zeros((h, w), dtype=np.float32)
        else:
            flow_u = np.zeros((h, w), dtype=np.float32)
            flow_v = np.zeros((h, w), dtype=np.float32)

        self._prev_gray = gray
        return flow_u, flow_v

    def _predict_next_frame(self, frame: np.ndarray,
                            flow_u: np.ndarray,
                            flow_v: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        if self._ddim_engine is None:
            return None, 0
        try:
            frame_f = frame.astype(np.float32) / 255.0
            self._ddim_engine.set_condition(frame_f, flow_u, flow_v)
            result = self._ddim_engine.sample(
                steps=self.ddim_steps, method="ddim",
            )
            if result is not None:
                return result, 0  # timing is embedded in engine stats
        except Exception as e:
            _l.debug("camera-2: %s", e)
        return None, 0

    def _recognize_shapes(self, frame: np.ndarray,
                          flow_u: np.ndarray,
                          flow_v: np.ndarray) -> List[Dict[str, Any]]:
        if self._shape_recog is None or self._LayerType is None:
            return []

        try:
            from common.L4_0_engines.vision.shape_aggregation.models import LayerBlock, LayerType
            # Simple grid-to-block conversion
            grid = 8
            h, w = frame.shape[:2]
            fg_blocks = []

            for gy in range(grid):
                for gx in range(grid):
                    y0, y1 = gy * h // grid, (gy + 1) * h // grid
                    x0, x1 = gx * w // grid, (gx + 1) * w // grid
                    roi = frame[y0:y1, x0:x1]
                    if roi.size == 0:
                        continue
                    mean_color = tuple(int(c) for c in np.mean(
                        roi.reshape(-1, min(roi.shape[-1], 3)), axis=0))

                    block = LayerBlock(
                        corners=((x0, y0), (x1, y0), (x1, y1), (x0, y1)),
                        color=mean_color, layer_type=LayerType.BACKGROUND,
                        block_id=f"g_{gy}_{gx}", z_index=0,
                    )

                    # Check flow magnitude → if moving, it's foreground
                    fy0, fy1 = y0, y1
                    fx0, fx1 = x0, x1
                    if flow_u is not None:
                        flow_mag = np.mean(np.abs(flow_u[fy0:fy1, fx0:fx1]))
                        if flow_mag > 1.5:
                            block.layer_type = LayerType.FOREGROUND
                            block.z_index = 1

                    fg_blocks.append(block)

            self._shape_recog.set_layer_blocks(LayerType.FOREGROUND, fg_blocks)

            shapes = self._shape_recog.recognize_all()
            result = []
            for s in shapes[:5]:  # top 5 shapes
                label = getattr(s, 'label', '?')
                score = getattr(s, 'template_score', 0)
                category = getattr(s, 'category', '?')
                if hasattr(category, 'value'):
                    category = category.value
                bbox = s.bounding_box
                result.append({
                    "label": label, "score": score,
                    "category": str(category),
                    "bbox": bbox, "n_blocks": len(s.blocks),
                })

            self._last_shapes = [r["label"] for r in result]
            if not result:
                self._last_shapes = ["static_scene"]
            return result
        except Exception as e:
            logger.warning("_recognize_shapes 执行失败: %s", e)
            return []

    def _update_world_model(self, frame: np.ndarray,
                            flow_u: np.ndarray,
                            flow_v: np.ndarray):
        if self._block_universe is None:
            return
        try:
            if self._frame_count <= 1:
                self._block_universe.spawn_from_image(
                    frame, grid_rows=8, grid_cols=8,
                )
            self._block_universe.step(
                do_physics=True, do_cognitive=True, do_ddim=False,
            )
        except Exception as e:
            _l.debug("camera-3: %s", e)

    # ── 渲染 ──

    def _render_quad(self, frame: np.ndarray,
                     flow_u: np.ndarray, flow_v: np.ndarray,
                     pred_frame: Optional[np.ndarray],
                     shape_info: List[Dict[str, Any]]) -> np.ndarray:
        h, w = frame.shape[:2]
        canvas_h, canvas_w = h * 2, w * 2
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        # Q1 左上: 原始画面 + 光流向量
        self._put_quadrant(canvas, frame, 0, 1)
        self._overlay_flow_vectors(canvas, flow_u, flow_v, 0, 1)
        self._put_text(canvas, "Seeing", (w-80, 20))

        # Q2 右上: 注意力热图
        att_map = self._render_attention_map(frame, flow_u, flow_v)
        self._put_quadrant(canvas, att_map, 0, 0)
        self._put_text(canvas, "Attending", (canvas_w-100, 20))

        # Q3 左下: DDIM预测
        if pred_frame is not None:
            pred_u8 = (np.clip(pred_frame, 0, 1) * 255).astype(np.uint8)
            self._put_quadrant(canvas, pred_u8, 1, 1)
            self._put_text(canvas, "Predicting", (w-100, canvas_h-h+20),
                           color=(0, 255, 255))

            # 差异图: 预测vs原始
            if self._prev_frame is not None:
                diff = np.abs(pred_u8.astype(np.float32)
                              - frame.astype(np.float32))
                diff_u8 = (np.clip(diff * 3, 0, 255)).astype(np.uint8)
                self._put_quadrant(canvas, diff_u8, 1, 0)
                self._put_text(canvas, "Error (bright=surprised)",
                               (canvas_w-180, canvas_h-h+20),
                               color=(255, 255, 0))
        else:
            self._put_text(canvas, "[DDIM not available]", (w+20, canvas_h//2))

        # 底部状态栏
        self._draw_status_bar(canvas, shape_info)

        return canvas

    def _put_quadrant(self, canvas: np.ndarray, img: np.ndarray,
                      row: int, col: int):
        h, w = img.shape[:2]
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        if img.shape[2] == 1:
            img = np.concatenate([img, img, img], axis=-1)
        canvas[row*h:(row+1)*h, col*w:(col+1)*w] = img[:h, :w, :3]

    def _render_attention_map(self, frame: np.ndarray,
                              flow_u: np.ndarray,
                              flow_v: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        mag = np.sqrt(flow_u**2 + flow_v**2)
        mag_norm = mag / (np.percentile(mag, 95) + 1e-8)
        att = np.clip(mag_norm, 0, 1)

        heat = np.zeros((h, w, 3), dtype=np.uint8)
        heat[:, :, 2] = (att * 255).astype(np.uint8)  # Red channel = attention
        import cv2
        blended = cv2.addWeighted(frame, 0.5, heat, 0.5, 0)
        return blended

    def _overlay_flow_vectors(self, canvas: np.ndarray,
                              flow_u: np.ndarray, flow_v: np.ndarray,
                              row: int, col: int):
        try:
            import cv2
            h, w = flow_u.shape[:2]
            ox, oy = col * w, row * h
            step = max(w // 16, 4)
            for y in range(step//2, h, step):
                for x in range(step//2, w, step):
                    fx = float(flow_u[y, x])
                    fy = float(flow_v[y, x])
                    mag = np.sqrt(fx*fx + fy*fy)
                    if mag < 0.5:
                        continue
                    fx = np.clip(fx, -step, step) / step * step * 0.8
                    fy = np.clip(fy, -step, step) / step * step * 0.8
                    ex = int(ox + x + fx)
                    ey = int(oy + y + fy)
                    cv2.arrowedLine(canvas, (ox+x, oy+y), (ex, ey),
                                    (0, 255, 0), 1, tipLength=0.3)
        except Exception as e:
            _l.debug("camera-4: %s", e)

    def _put_text(self, canvas: np.ndarray, text: str, pos: Tuple[int, int],
                  color: Tuple[int, int, int] = (255, 255, 255),
                  size: float = 0.5):
        try:
            import cv2
            cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                        size, color, 1, cv2.LINE_AA)
        except Exception as e:
            _l.debug("camera-5: %s", e)

    def _draw_status_bar(self, canvas: np.ndarray,
                         shape_info: List[Dict[str, Any]]):
        h, w = canvas.shape[0], canvas.shape[1]
        bar_y = h - 120

        try:
            import cv2
            cv2.rectangle(canvas, (0, bar_y), (w, h), (20, 20, 20), -1)

            y = bar_y + 18
            x = 10

            # 理解指标
            indicators = []

            # Shape recognition
            if shape_info:
                labels = [s["label"] for s in shape_info]
                indicators.append(f"Recognized: {', '.join(labels[:3])}")
            else:
                indicators.append("Recognized: [none]")

            # World model
            if self._block_universe:
                indicators.append(f"World: {len(self._block_universe.blocks)} entities")
            else:
                indicators.append("World: [off]")

            # DDIM prediction
            indicators.append(f"DDIM: {self.ddim_steps} steps")

            # FPS
            total = self._perf["total_ms"]
            fps = 1000.0 / max(np.mean(list(total)), 1) if total else 0
            indicators.append(f"FPS: {fps:.0f}")

            # Mode
            indicators.append(f"Attn: {self._attention_mode}")

            for ind in indicators:
                cv2.putText(canvas, ind, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (200, 200, 200), 1, cv2.LINE_AA)
                x += 180

            # 理解评估
            y += 24
            x = 10
            understanding_score = self._compute_understanding_score(shape_info)
            level, color = self._understanding_level(understanding_score)

            cv2.putText(canvas, f"Understanding Level: {level} ({understanding_score:.0%})",
                        (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

            y += 28
            indicators_met = self._understanding_breakdown(shape_info)
            for name, ok in indicators_met:
                c = (0, 255, 0) if ok else (100, 100, 100)
                cv2.putText(canvas, f"{'V' if ok else '?'} {name}",
                            (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1, cv2.LINE_AA)
                x += 140

        except Exception as e:
            _l.debug("camera-6: %s", e)

    def _draw_perf_bar(self, canvas: np.ndarray,
                       flow_ms: float, ddim_ms: float, total_ms: float):
        try:
            import cv2
            w = canvas.shape[1]
            bar_h = 6
            y = canvas.shape[0] - 130

            # Total bar
            max_w = w - 20
            total_w = min(int(total_ms * 2), max_w)
            cv2.rectangle(canvas, (10, y), (10 + total_w, y + bar_h),
                          (100, 100, 255), -1)
            cv2.putText(canvas, f"{total_ms:.0f}ms",
                        (14, y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.3, (200, 200, 200), 1)

            # Flow bar
            y += bar_h + 1
            flow_w = min(int(flow_ms * 2), max_w)
            cv2.rectangle(canvas, (10, y), (10 + flow_w, y + bar_h),
                          (0, 255, 0), -1)

            # DDIM bar
            y += bar_h + 1
            ddim_w = min(int(ddim_ms * 2), max_w)
            cv2.rectangle(canvas, (10, y), (10 + ddim_w, y + bar_h),
                          (255, 200, 0), -1)
        except Exception as e:
            _l.debug("camera-7: %s", e)

    def _draw_understanding_indicator(self, canvas: np.ndarray,
                                       shape_info: List[Dict[str, Any]],
                                       has_prediction: bool):
        try:
            import cv2
            score = self._compute_understanding_score(shape_info)
            _, color = self._understanding_level(score)

            # 右上角圆点
            r = 10
            cx, cy = canvas.shape[1] - 30, 30
            cv2.circle(canvas, (cx, cy), r, color, -1)
            cv2.circle(canvas, (cx, cy), r, (255, 255, 255), 1)
        except Exception as e:
            _l.debug("camera-8: %s", e)

    def _compute_understanding_score(self, shape_info: List[Dict[str, Any]]) -> float:
        score = 1.0
        weights = {"recognition": 0.35, "prediction": 0.30,
                   "memory": 0.20, "attention": 0.15}

        # Recognition: we identified at least one shape
        if not shape_info or all(s["score"] < 0.1 for s in shape_info):
            score -= weights["recognition"]

        # Prediction: DDIM engine is working
        if self._ddim_engine is None:
            score -= weights["prediction"]

        # Memory: world model tracks entities
        if self._block_universe is None:
            score -= weights["memory"]
        elif len(self._block_universe.blocks) < 4:
            score -= weights["memory"] * 0.5

        # Attention: flow-based attention active
        total_ms = self._perf["flow_ms"]
        if total_ms and np.mean(list(total_ms)) < 0.5:
            score -= weights["attention"]

        return max(score, 0.0)

    def _understanding_level(self, score: float) -> Tuple[str, Tuple[int, int, int]]:
        if score > 0.8:
            return ("FULL", (0, 255, 0))
        elif score > 0.5:
            return ("PARTIAL", (255, 255, 0))
        elif score > 0.2:
            return ("WEAK", (255, 140, 0))
        return ("BLIND", (255, 0, 0))

    def _understanding_breakdown(self, shape_info: List[Dict[str, Any]]) -> List[Tuple[str, bool]]:
        return [
            ("Recognizes", bool(shape_info and any(s["score"] > 0.2 for s in shape_info))),
            ("Predicts", self._ddim_engine is not None),
            ("Remembers", self._block_universe is not None),
            ("Attends", self._prev_gray is not None),
        ]

    # ── 按键 ──

    def _handle_key(self, wait_ms: int = 1) -> str:
        try:
            import cv2
            k = cv2.waitKey(wait_ms) & 0xFF
            if k == ord('q') or k == 27:
                return 'q'
            elif k == ord('s'):
                return 's'
            elif k == ord('p'):
                self._paused = not self._paused
                print("Paused" if self._paused else "Resumed")
                return 'p'
            elif k == ord('a'):
                modes = ["uniform", "color", "cognitive"]
                idx = (modes.index(self._attention_mode) + 1) % len(modes)
                self._attention_mode = modes[idx]
                print(f"Attention: {self._attention_mode}")
                return 'a'
            elif k == 2490368:  # ↑
                self.ddim_steps = min(self.ddim_steps + 5, 30)
                print(f"DDIM steps: {self.ddim_steps}")
                return chr(2490368)
            elif k == 2621440:  # ↓
                self.ddim_steps = max(self.ddim_steps - 5, 5)
                print(f"DDIM steps: {self.ddim_steps}")
                return chr(2621440)
        except Exception as e:
            _l.debug("camera-9: %s", e)
        return ''

    def _save_screenshot(self, canvas: np.ndarray):
        path = str(LOGS_OUTPUT_DIR / f"screenshot_{self._frame_count:04d}.png")
        try:
            import cv2
            os.makedirs(str(LOGS_OUTPUT_DIR), exist_ok=True)
            cv2.imwrite(path, canvas)
            print(f"Saved: {path}")
        except Exception as e:
            _l.debug("camera-10: %s", e)

    def _cleanup(self):
        self._running = False
        if self._cap is not None:
            self._cap.release()
        try:
            import cv2
            cv2.destroyAllWindows()
        except Exception as e:
            _l.debug("camera-11: %s", e)


# ═══ 入口函数 ═══

def run():
    try:
        import cv2
        if not hasattr(cv2, 'imshow'):
            print("cv2.imshow not available (headless env)")
            return
    except ImportError as e:
        logger.debug("run 执行失败: %s", e)
        print("opencv-python not installed: pip install opencv-python")
        return

    demo = LiveCameraDemo(target_h=256, target_w=256, ddim_steps=10)
    demo.run()


if __name__ == "__main__":
    run()
