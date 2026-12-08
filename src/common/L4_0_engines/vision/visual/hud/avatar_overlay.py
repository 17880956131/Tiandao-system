# -*- coding: utf-8 -*-
"""

虚拟屏虚拟形象叠加层 — AvatarOverlay
======================================

在虚拟屏画布上叠加 SelfGeneratedAvatar 生成的视觉形象，
让认知矩阵的内在形象可见于虚拟屏中。

这本质上就是"认知意识矩阵在虚拟屏中的自我呈现"——
不是克隆人脸，而是投影内在状态。

用法:
  overlay = AvatarOverlay()
  state = self_avatar.read_consciousness(system)
  rgba = self_avatar.generate(state)
  composite = overlay.compose(screen_image, rgba, state)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import logging
_logger = logging.getLogger(__name__)

try:
    from PIL import Image, ImageDraw, ImageFont
    _PIL_OK = True
except ImportError as e:
    _logger.debug("avatar_overlay 执行失败: %s", e)
    _PIL_OK = False


class AvatarOverlay(BaseModule):
    """虚拟屏虚拟形象叠加层

    将 SelfGeneratedAvatar 生成的 RGBA 形象叠加到虚拟屏截图上，
    附加状态信息条。
    """

    def __init__(self, avatar_size: int = 128):
        self._avatar_size = avatar_size
        self._position = "bottom_right"
        self._opacity = 0.85
        self._show_status = True
        self._overlay_count = 0

    def compose(self, screen_image: np.ndarray,
                avatar_rgba: Optional[np.ndarray],
                state=None,
                face_result=None) -> Optional[np.ndarray]:
        """将虚拟形象叠加到虚拟屏截图上

        Args:
            screen_image: 虚拟屏截图 (H, W, 3) BGR/RGB
            avatar_rgba: 认知矩阵生成的 RGBA 形象
            state: AvatarState 对象 (可选)
            face_result: FaceResult 对象 (可选，物理世界人脸)

        Returns:
            合成后的图像 (H, W, 3) 或 None
        """
        if screen_image is None:
            return None
        if not _PIL_OK:
            return screen_image

        self._overlay_count += 1

        try:
            composite = screen_image.copy()
            h, w = composite.shape[:2]

            if avatar_rgba is not None:
                composite = self._blend_avatar(composite, avatar_rgba, w, h)

            if state and self._show_status:
                composite = self._draw_status_bar(composite, state, w)

            if face_result and face_result.found:
                composite = self._draw_face_indicator(composite, face_result, w, h)

        except Exception as e:
            _logger.warning("compose 执行失败: %s", e)

        return composite

    def _blend_avatar(self, composite: np.ndarray, avatar: np.ndarray,
                      w: int, h: int) -> np.ndarray:
        """将 RGBA 形象混合到画面上"""
        asize = self._avatar_size

        # 位置计算
        margin = 12
        if self._position == "bottom_right":
            ax = w - asize - margin
            ay = h - asize - margin
        elif self._position == "bottom_left":
            ax = margin
            ay = h - asize - margin
        elif self._position == "top_right":
            ax = w - asize - margin
            ay = margin
        else:
            ax = w - asize - margin
            ay = h - asize - margin

        ax = max(0, min(w - asize, ax))
        ay = max(0, min(h - asize, ay))

        # 缩放
        try:
            pil_avatar = Image.fromarray(avatar).resize((asize, asize), Image.LANCZOS)
        except Exception as e:
            _logger.warning("_blend_avatar 执行失败: %s", e)
            return composite

        avatar_arr = np.array(pil_avatar).astype(np.float32)

        # alpha 混合
        roi = composite[ay:ay + asize, ax:ax + asize].astype(np.float32)
        alpha = avatar_arr[:, :, 3:4] / 255.0 * self._opacity

        blended = avatar_arr[:, :, :3] * alpha + roi * (1 - alpha)
        composite[ay:ay + asize, ax:ax + asize] = np.clip(blended, 0, 255).astype(np.uint8)

        return composite

    def _draw_status_bar(self, composite: np.ndarray, state, w: int) -> np.ndarray:
        """绘制底部状态条"""
        try:
            pil = Image.fromarray(composite)
            draw = ImageDraw.Draw(pil)

            bar_h = 24
            bar_y = composite.shape[0] - bar_h
            draw.rectangle([0, bar_y, w, composite.shape[0]],
                          fill=(0, 0, 0, 180))

            lines = [
                f"E:{state.energy:.2f} C:{state.coherence:.2f} "
                f"En:{state.entropy:.2f} P:{state.purity:.2f}",
            ]
            if state.concept_seeds:
                top = state.concept_seeds[0][:20] if state.concept_seeds[0] else "-"
                lines.append(f"#{state.step} | {top}")

            y = bar_y + 3
            for line in lines[:2]:
                draw.text((6, y), line, fill=(200, 200, 200, 255))
                y += 10

            composite = np.array(pil)
        except Exception as e:
            _logger.warning("_draw_status_bar 执行失败: %s", e)
        return composite

    def _draw_face_indicator(self, composite: np.ndarray,
                             face_result, w: int, h: int) -> np.ndarray:
        """在物理人脸位置绘制指示框"""
        try:
            bbox = face_result.bbox
            x, y, bw, bh = [int(v) for v in bbox]
            if bw < 10 or bh < 10:
                return composite

            pil = Image.fromarray(composite)
            draw = ImageDraw.Draw(pil)

            # 外框
            draw.rectangle([x - 2, y - 2, x + bw + 2, y + bh + 2],
                          outline=(0, 255, 128, 180), width=1)
            # 表情标签
            expr = face_result.expression or "?"
            draw.text((x, y - 16), expr, fill=(0, 255, 128, 220))

            composite = np.array(pil)
        except Exception as e:
            _logger.warning("_draw_face_indicator 执行失败: %s", e)
        return composite

    def set_position(self, pos: str):
        self._position = pos

    def set_size(self, size: int):
        self._avatar_size = max(32, min(512, size))

    def set_opacity(self, opacity: float):
        self._opacity = max(0.1, min(1.0, opacity))

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "overlay_count": self._overlay_count,
            "position": self._position,
            "size": self._avatar_size,
        }


__all__ = ["AvatarOverlay"]
