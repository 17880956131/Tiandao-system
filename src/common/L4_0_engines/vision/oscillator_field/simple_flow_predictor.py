# -*- coding: utf-8 -*-
"""
简化光流预测器 — SimpleFlowPredictor

当无法导入完整 OpticalFlowPredictor 时使用的简化版本。
"""


from __future__ import annotations

import numpy as np
import logging
_logger = logging.getLogger(__name__)


class SimpleFlowPredictor:
    """简化光流预测器（当无法导入完整版本时使用）"""

    def __init__(self):
        self.prev_frame = None
        self.prev_gray = None

    def predict(self, frame: np.ndarray) -> np.ndarray:
        """预测光流"""
        try:
            import cv2
            if frame.ndim == 3:
                gray = cv2.cvtColor(
                    np.clip(frame * 255, 0, 255).astype(np.uint8),
                    cv2.COLOR_RGB2GRAY
                )
            else:
                gray = np.clip(frame * 255, 0, 255).astype(np.uint8)

            if self.prev_gray is None:
                self.prev_gray = gray
                return np.zeros((frame.shape[0], frame.shape[1], 2), dtype=np.float32)

            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray, gray, None,
                0.5, 3, 15, 3, 5, 1.2, 0
            )

            self.prev_gray = gray
            return flow.astype(np.float32)
        except ImportError as e:
            _logger.debug("predict 执行失败: %s", e)
            h = frame.shape[0] if frame.ndim >= 2 else 1
            w = frame.shape[1] if frame.ndim >= 2 else 1
            return np.zeros((h, w, 2), dtype=np.float32)
