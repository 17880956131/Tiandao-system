# -*- coding: utf-8 -*-
"""
光流插帧器 — FlowInterpolator

用光流场在关键帧之间插值，减少扩散生成步数。
"""


from __future__ import annotations

from typing import List, Tuple

import numpy as np
import logging
_logger = logging.getLogger(__name__)


class FlowInterpolator:
    """
    光流插帧器 — 用光流场在关键帧之间插值

    核心思想:
    - 只生成关键帧（如每5帧生成1帧）
    - 中间帧用光流 warp + 融合
    - 减少 80% 的扩散生成步数

    技术参考: RIFE、MEMC-Net
    """

    def __init__(self, refinement: float = 0.5):
        self.refinement = refinement

    def interpolate(self, frame0: np.ndarray, frame1: np.ndarray,
                    flow_forward: np.ndarray, flow_backward: np.ndarray,
                    t: float = 0.5) -> np.ndarray:
        """
        在两帧之间插值

        Args:
            frame0, frame1: 前后帧
            flow_forward: frame0 → frame1 光流
            flow_backward: frame1 → frame0 光流
            t: 插值位置 (0.5 = 中间)

        Returns:
            插值帧
        """
        h, w = frame0.shape[:2]

        # 确保 flow 尺寸正确
        if flow_forward.shape[:2] != (h, w):
            import cv2
            flow_forward = cv2.resize(flow_forward, (w, h))
            flow_backward = cv2.resize(flow_backward, (w, h))

        # 时间 t 的光流
        flow_t_forward = flow_forward * t
        flow_t_backward = flow_backward * (1 - t)

        # Warp 两帧
        warped0 = self._warp_frame(frame0, flow_t_forward)
        warped1 = self._warp_frame(frame1, -flow_t_backward)

        # 融合
        blended = (1 - t) * warped0 + t * warped1

        # 优化（去伪影）
        refined = self._refine(blended)

        return np.clip(refined, 0, 255).astype(np.uint8)

    def _warp_frame(self, frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """光流 warp"""
        try:
            import cv2
            h, w = frame.shape[:2]

            if flow.ndim == 3:
                flow_u, flow_v = flow[:, :, 0], flow[:, :, 1]
            else:
                flow_u, flow_v = flow, np.zeros_like(flow)

            yy, xx = np.mgrid[0:h, 0:w]
            map_x = (xx + flow_u).astype(np.float32)
            map_y = (yy + flow_v).astype(np.float32)

            if frame.ndim == 3:
                warped = np.zeros_like(frame)
                for c in range(frame.shape[2]):
                    warped[:, :, c] = cv2.remap(
                        frame[:, :, c].astype(np.float32),
                        map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE
                    )
                return warped
            else:
                return cv2.remap(frame.astype(np.float32), map_x, map_y,
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        except ImportError as e:
            _logger.debug("_warp_frame 执行失败: %s", e)
            return frame.astype(np.float32)

    def _refine(self, frame: np.ndarray) -> np.ndarray:
        """帧优化（双边滤波去伪影）"""
        try:
            import cv2
            refined = cv2.bilateralFilter(frame.astype(np.uint8), 5, 50, 50)
            blended = cv2.addWeighted(
                frame.astype(np.uint8), 1 - self.refinement,
                refined, self.refinement, 0
            )
            return blended.astype(np.float32)
        except ImportError as e:
            _logger.debug("_refine 执行失败: %s", e)
            return frame

    def interpolate_sequence(self, keyframes: List[np.ndarray],
                             flows: List[Tuple[np.ndarray, np.ndarray]],
                             interval: int = 5) -> List[np.ndarray]:
        """
        从关键帧生成完整序列

        Args:
            keyframes: 关键帧列表（如 frame0, frame5, frame10）
            flows: 光流对列表 [(flow0_5_fwd, flow0_5_bwd), ...]
            interval: 关键帧间隔

        Returns:
            完整帧序列（包含插值帧）
        """
        full_sequence = []

        for i in range(len(keyframes) - 1):
            frame0 = keyframes[i]
            frame1 = keyframes[i + 1]
            flow_fwd, flow_bwd = flows[i]

            # 添加 frame0
            full_sequence.append(frame0)

            # 插值中间帧
            for t_idx in range(1, interval):
                t = t_idx / interval
                interp_frame = self.interpolate(frame0, frame1, flow_fwd, flow_bwd, t)
                full_sequence.append(interp_frame)

        # 添加最后一个关键帧
        if keyframes:
            full_sequence.append(keyframes[-1])

        return full_sequence
