# -*- coding: utf-8 -*-
"""LiveCameraDemo 渲染模块 - 四象限/热图/状态栏/性能条"""
from __future__ import annotations

import logging
from typing import Any, List, Optional, Tuple

import numpy as np

_l = logging.getLogger(__name__)

from common.L5_2_services.live.camera.demo.types import (
    ATTENTION_MODES,
    UNDERSTANDING_WEIGHTS,
    FlowPair,
    Frame,
    PerfDict,
    ShapeList,
)

# ═══ 工具函数 ═══

def put_quadrant(canvas: Frame, img: Frame, row: int, col: int) -> None:
    """将图像放入象限"""
    h, w = img.shape[:2]
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[2] == 1:
        img = np.concatenate([img, img, img], axis=-1)
    canvas[row*h:(row+1)*h, col*w:(col+1)*w] = img[:h, :w, :3]


def render_attention_map(frame: Frame, flow_u: Frame, flow_v: Frame) -> Frame:
    """渲染注意力热图"""
    h, w = frame.shape[:2]
    mag = np.sqrt(flow_u**2 + flow_v**2)
    mag_norm = mag / (np.percentile(mag, 95) + 1e-8)
    att = np.clip(mag_norm, 0, 1)

    heat = np.zeros((h, w, 3), dtype=np.uint8)
    heat[:, :, 2] = (att * 255).astype(np.uint8)
    import cv2
    blended = cv2.addWeighted(frame, 0.5, heat, 0.5, 0)
    return blended


def overlay_flow_vectors(canvas: Frame, flow_u: Frame, flow_v: Frame,
                         row: int, col: int) -> None:
    """在象限上叠加光流向量"""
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
                fx_clamped = np.clip(fx, -step, step) / step * step * 0.8
                fy_clamped = np.clip(fy, -step, step) / step * step * 0.8
                ex = int(ox + x + fx_clamped)
                ey = int(oy + y + fy_clamped)
                cv2.arrowedLine(canvas, (ox+x, oy+y), (ex, ey),
                                (0, 255, 0), 1, tipLength=0.3)
    except Exception as e:
        _l.debug("camera-4: %s", e)


def put_text(canvas: Frame, text: str, pos: Tuple[int, int],
             color: Tuple[int, int, int] = (255, 255, 255),
             size: float = 0.5) -> None:
    """在画布上绘制文字"""
    try:
        import cv2
        cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, 1, cv2.LINE_AA)
    except Exception as e:
        _l.debug("camera-5: %s", e)


# ═══ 四象限渲染 ═══

def render_quad(canvas: Frame, frame: Frame,
                flow_u: Frame, flow_v: Frame,
                pred_frame: Optional[Frame],
                shape_info: ShapeList,
                prev_frame: Optional[Frame],
                block_universe: Any,
                attention_mode: str,
                ddim_steps: int,
                perf: PerfDict) -> Frame:
    """渲染四象限主函数"""
    h, w = frame.shape[:2]
    canvas_h, canvas_w = h * 2, w * 2

    put_quadrant(canvas, frame, 0, 1)
    overlay_flow_vectors(canvas, flow_u, flow_v, 0, 1)
    put_text(canvas, "Seeing", (w-80, 20))

    att_map = render_attention_map(frame, flow_u, flow_v)
    put_quadrant(canvas, att_map, 0, 0)
    put_text(canvas, "Attending", (canvas_w-100, 20))

    if pred_frame is not None:
        pred_u8 = (np.clip(pred_frame, 0, 1) * 255).astype(np.uint8)
        put_quadrant(canvas, pred_u8, 1, 1)
        put_text(canvas, "Predicting", (w-100, canvas_h-h+20),
                 color=(0, 255, 255))
        if prev_frame is not None:
            diff = np.abs(pred_u8.astype(np.float32)
                          - frame.astype(np.float32))
            diff_u8 = (np.clip(diff * 3, 0, 255)).astype(np.uint8)
            put_quadrant(canvas, diff_u8, 1, 0)
            put_text(canvas, "Error (bright=surprised)",
                     (canvas_w-180, canvas_h-h+20), color=(255, 255, 0))
    else:
        put_text(canvas, "[DDIM not available]", (w+20, canvas_h//2))

    return canvas


# ═══ 状态栏 ═══

def draw_status_bar(canvas: Frame, shape_info: ShapeList,
                    block_universe: Any, ddim_steps: int,
                    attention_mode: str, perf: PerfDict,
                    understanding_score: float) -> None:
    """绘制底部状态栏"""
    h, w = canvas.shape[0], canvas.shape[1]
    bar_y = h - 120

    try:
        import cv2
        cv2.rectangle(canvas, (0, bar_y), (w, h), (20, 20, 20), -1)
        y = bar_y + 18
        x = 10

        indicators = []
        if shape_info:
            labels = [s["label"] for s in shape_info]
            indicators.append(f"Recognized: {', '.join(labels[:3])}")
        else:
            indicators.append("Recognized: [none]")

        if block_universe:
            indicators.append(f"World: {len(block_universe.blocks)} entities")
        else:
            indicators.append("World: [off]")

        indicators.append(f"DDIM: {ddim_steps} steps")

        total = perf["total_ms"]
        fps = 1000.0 / max(np.mean(list(total)), 1) if total else 0
        indicators.append(f"FPS: {fps:.0f}")
        indicators.append(f"Attn: {attention_mode}")

        for ind in indicators:
            cv2.putText(canvas, ind, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (200, 200, 200), 1, cv2.LINE_AA)
            x += 180

        y += 24
        x = 10
        level, color = get_understanding_level(understanding_score)
        cv2.putText(canvas, f"Understanding Level: {level} ({understanding_score:.0%})",
                    (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

        y += 28
        indicators_met = get_understanding_breakdown(shape_info, block_universe, perf)
        for name, ok in indicators_met:
            c = (0, 255, 0) if ok else (100, 100, 100)
            cv2.putText(canvas, f"{'V' if ok else '?'} {name}",
                        (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1, cv2.LINE_AA)
            x += 140
    except Exception as e:
        _l.debug("camera-6: %s", e)


# ═══ 性能条 ═══

def draw_perf_bar(canvas: Frame, flow_ms: float,
                  ddim_ms: float, total_ms: float) -> None:
    """绘制性能条"""
    try:
        import cv2
        w = canvas.shape[1]
        bar_h = 6
        y = canvas.shape[0] - 130
        max_w = w - 20

        total_w = min(int(total_ms * 2), max_w)
        cv2.rectangle(canvas, (10, y), (10 + total_w, y + bar_h),
                      (100, 100, 255), -1)
        cv2.putText(canvas, f"{total_ms:.0f}ms",
                    (14, y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3, (200, 200, 200), 1)

        y += bar_h + 1
        flow_w = min(int(flow_ms * 2), max_w)
        cv2.rectangle(canvas, (10, y), (10 + flow_w, y + bar_h),
                      (0, 255, 0), -1)

        y += bar_h + 1
        ddim_w = min(int(ddim_ms * 2), max_w)
        cv2.rectangle(canvas, (10, y), (10 + ddim_w, y + bar_h),
                      (255, 200, 0), -1)
    except Exception as e:
        _l.debug("camera-7: %s", e)


# ═══ 理解指示灯 ═══

def draw_understanding_indicator(canvas: Frame,
                                  understanding_score: float) -> None:
    """绘制右上角理解指示灯"""
    try:
        import cv2
        _, color = get_understanding_level(understanding_score)
        r = 10
        cx, cy = canvas.shape[1] - 30, 30
        cv2.circle(canvas, (cx, cy), r, color, -1)
        cv2.circle(canvas, (cx, cy), r, (255, 255, 255), 1)
    except Exception as e:
        _l.debug("camera-8: %s", e)


# ═══ 理解评估 ═══

def compute_understanding_score(shape_info: ShapeList,
                                ddim_engine: Any,
                                block_universe: Any,
                                perf: PerfDict) -> float:
    """计算理解分数"""
    score = 1.0

    if not shape_info or all(s["score"] < 0.1 for s in shape_info):
        score -= UNDERSTANDING_WEIGHTS["recognition"]

    if ddim_engine is None:
        score -= UNDERSTANDING_WEIGHTS["prediction"]

    if block_universe is None:
        score -= UNDERSTANDING_WEIGHTS["memory"]
    elif len(block_universe.blocks) < 4:
        score -= UNDERSTANDING_WEIGHTS["memory"] * 0.5

    total_ms = perf["flow_ms"]
    if total_ms and np.mean(list(total_ms)) < 0.5:
        score -= UNDERSTANDING_WEIGHTS["attention"]

    return max(score, 0.0)


def get_understanding_level(score: float) -> Tuple[str, Tuple[int, int, int]]:
    """获取理解等级和颜色"""
    if score > 0.8:
        return ("FULL", (0, 255, 0))
    elif score > 0.5:
        return ("PARTIAL", (255, 255, 0))
    elif score > 0.2:
        return ("WEAK", (255, 140, 0))
    return ("BLIND", (255, 0, 0))


def get_understanding_breakdown(shape_info: ShapeList,
                                 block_universe: Any,
                                 perf: PerfDict) -> List[Tuple[str, bool]]:
    """获取理解评估明细"""
    return [
        ("Recognizes", bool(shape_info and any(s["score"] > 0.2 for s in shape_info))),
        ("Predicts", block_universe is not None),
        ("Remembers", block_universe is not None),
        ("Attends", bool(perf["flow_ms"])),
    ]


# ═══ 按键处理 ═══

def handle_key(paused: bool, attention_mode: str,
               ddim_steps: int, wait_ms: int = 1) -> Tuple[str, bool, str, int]:
    """处理按键输入，返回(key, new_paused, new_attention_mode, new_ddim_steps)"""
    try:
        import cv2
        k = cv2.waitKey(wait_ms) & 0xFF

        if k == ord('q') or k == 27:
            return 'q', paused, attention_mode, ddim_steps
        elif k == ord('s'):
            return 's', paused, attention_mode, ddim_steps
        elif k == ord('p'):
            new_paused = not paused
            print("Paused" if new_paused else "Resumed")
            return 'p', new_paused, attention_mode, ddim_steps
        elif k == ord('a'):
            idx = (ATTENTION_MODES.index(attention_mode) + 1) % len(ATTENTION_MODES)
            new_attention_mode = ATTENTION_MODES[idx]
            print(f"Attention: {new_attention_mode}")
            return 'a', paused, new_attention_mode, ddim_steps
        elif k == 2490368:  # ↑
            new_ddim_steps = min(ddim_steps + 5, 30)
            print(f"DDIM steps: {new_ddim_steps}")
            return chr(2490368), paused, attention_mode, new_ddim_steps
        elif k == 2621440:  # ↓
            new_ddim_steps = max(ddim_steps - 5, 5)
            print(f"DDIM steps: {new_ddim_steps}")
            return chr(2621440), paused, attention_mode, new_ddim_steps
    except Exception as e:
        _l.debug("camera-9: %s", e)
    return '', paused, attention_mode, ddim_steps


# ═══ 截图保存 ═══

def save_screenshot(canvas: Frame, frame_count: int, output_dir: Any) -> None:
    """保存截图"""
    from pathlib import Path
    path = Path(output_dir) / f"screenshot_{frame_count:04d}.png"
    try:
        import cv2
        import os
        os.makedirs(str(output_dir), exist_ok=True)
        cv2.imwrite(str(path), canvas)
        print(f"Saved: {path}")
    except Exception as e:
        _l.debug("camera-10: %s", e)
