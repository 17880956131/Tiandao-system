# -*- coding: utf-8 -*-
"""
数字云台执行器 — Digital PTZ Executor（协议模拟实现）

[2026-10-26] 行动控制闭环的执行器方案：
  物理云台（TL-IPC48AW ONVIF PTZ）已实证"只应答不执行"（固件仅认 App 私有协议）。
  替代路径 = 数字云台（Digital PTZ）：用真实 4K 帧做裁剪窗口变换，模拟
  left/right/up/down/zoom 动作语义。真实帧 + 数字执行 = 协议模拟实现（用户明确要求）。

  "看清目标"= look_at(target)：把裁剪窗口中心对准目标（画面中目标坐标）→ 放大输出，
  模型即可在放大画面中看清目标细节（替代物理云台转向）。

禁假纪律：
  - 帧数据必须是真实摄像头帧（RTSP 拉流），数字裁剪是真实数据处理，禁止合成/噪声帧冒充。
  - 动作执行结果如实报告（窗口变换生效与否可实测），不冒充物理云台。

动作域：left/right/up/down（窗口平移）、zoom_in/zoom_out（窗口缩放）、
        stop（保持窗口）、center（回全画幅）、look_at(tx, ty)（窗口对准目标）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    _CV2_AVAILABLE = True
except Exception:  # pragma: no cover
    _CV2_AVAILABLE = False


@dataclass
class DptzResult:
    """数字云台动作结果"""
    success: bool
    message: str
    window: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    zoom: float = 1.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.success


class DigitalPtzExecutor:
    """数字云台 — 裁剪窗口状态机（配置驱动）"""

    ACTIONS = ("left", "right", "up", "down", "zoom_in", "zoom_out", "stop", "center", "look_at")

    def __init__(
        self,
        frame_width: int = 3840,
        frame_height: int = 2160,
        min_window: float = 0.12,     # 最小裁剪窗口（归一化宽度），对应最大数字变焦
        max_zoom: float = 8.0,
        device_id: str = "camera_dptz",
    ) -> None:
        self._fw = int(frame_width)
        self._fh = int(frame_height)
        self._min_win = float(min_window)
        self._max_zoom = float(max_zoom)
        self._device_id = device_id
        self._win: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)  # x0,y0,w,h 归一化
        self._zoom = 1.0

    # ── 窗口状态 ────────────────────────────────────────────────
    def window(self) -> Tuple[float, float, float, float]:
        return self._win

    def zoom(self) -> float:
        return self._zoom

    def _clamp(self) -> None:
        x0, y0, w, h = self._win
        w = max(self._min_win, min(1.0, w))
        h = max(self._min_win, min(1.0, h))
        x0 = max(0.0, min(1.0 - w, x0))
        y0 = max(0.0, min(1.0 - h, y0))
        self._win = (x0, y0, w, h)
        self._zoom = 1.0 / max(w, 1e-6)

    # ── 动作执行 ────────────────────────────────────────────────
    def execute(self, action: str, **kwargs) -> DptzResult:
        if action not in self.ACTIONS:
            return DptzResult(False, f"未知数字云台动作: {action}", window=self._win, zoom=self._zoom)
        x0, y0, w, h = self._win
        step = float(kwargs.get("step", 0.08))  # 平移量（窗口宽度比例）
        try:
            if action == "left":
                self._win = (x0 - step * w, y0, w, h)
            elif action == "right":
                self._win = (x0 + step * w, y0, w, h)
            elif action == "up":
                self._win = (x0, y0 - step * h, w, h)
            elif action == "down":
                self._win = (x0, y0 + step * h, w, h)
            elif action == "zoom_in":
                self._win = (x0 + 0.5 * w * 0.15, y0 + 0.5 * h * 0.15, w * 0.85, h * 0.85)
            elif action == "zoom_out":
                nw = min(1.0, w * 1.18)
                nh = min(1.0, h * 1.18)
                self._win = (max(0.0, x0 - (nw - w) / 2), max(0.0, y0 - (nh - h) / 2), nw, nh)
            elif action == "stop":
                pass  # 窗口保持
            elif action == "center":
                self._win = (0.0, 0.0, 1.0, 1.0)
            elif action == "look_at":
                tx = float(kwargs.get("tx", 0.5))
                ty = float(kwargs.get("ty", 0.5))
                # 窗口中心对准目标：目标在画面归一化坐标 (tx, ty)
                # 保持当前缩放，仅平移窗口使目标位于窗口中心
                cx = tx - w / 2.0
                cy = ty - h / 2.0
                self._win = (cx, cy, w, h)
                self._clamp()
                return DptzResult(True, f"窗口对准目标({tx:.2f},{ty:.2f})", window=self._win, zoom=self._zoom,
                                  extra={"target": (tx, ty)})
        except Exception as e:  # noqa: BLE001
            return DptzResult(False, f"数字云台动作 {action} 失败: {e}", window=self._win, zoom=self._zoom)
        self._clamp()
        return DptzResult(True, f"数字云台 {action} 生效 (zoom={self._zoom:.1f}x)", window=self._win, zoom=self._zoom)

    # ── 真实帧裁剪 ──────────────────────────────────────────────
    def crop(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """按当前窗口裁剪真实帧并放大输出。frame 必须为真实摄像头帧（H,W,C）。"""
        if not _CV2_AVAILABLE or frame is None:
            return None
        h, w = frame.shape[:2]
        x0, y0, cw, ch = self._win
        px0 = max(0, int(x0 * w))
        py0 = max(0, int(y0 * h))
        px1 = min(w, int((x0 + cw) * w))
        py1 = min(h, int((y0 + ch) * h))
        if px1 - px0 < 4 or py1 - py0 < 4:
            return None
        crop = frame[py0:py1, px0:px1]
        if (px1 - px0) < w or (py1 - py0) < h:  # 已放大，回填到全尺寸输出
            crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
        return crop

    def report(self) -> Dict[str, Any]:
        return {
            "type": "digital_ptz",
            "device": self._device_id,
            "frame_size": [self._fw, self._fh],
            "window": list(self._win),
            "zoom": round(self._zoom, 2),
            "max_zoom": self._max_zoom,
            "actions": list(self.ACTIONS),
            "mode": "protocol_simulation",  # 用户明确要求协议模拟实现
        }


def get_dptz_executor_from_config(config: Dict[str, Any]) -> DigitalPtzExecutor:
    """从设备配置构建数字云台（配置驱动）。"""
    return DigitalPtzExecutor(
        frame_width=int(config.get("frame_width", 3840)),
        frame_height=int(config.get("frame_height", 2160)),
        min_window=float(config.get("min_window", 0.12)),
        max_zoom=float(config.get("max_zoom", 8.0)),
        device_id=config.get("id", "camera_dptz"),
    )
