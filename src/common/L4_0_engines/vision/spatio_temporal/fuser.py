# -*- coding: utf-8 -*-
"""
时空融合器 - 保证跨帧一致性
"""

import cv2
import numpy as np
from collections import deque
from typing import Optional
from common.L3_0_base import BaseModule


class SpacetimeFuser(BaseModule):
    """时空融合器"""

    def __init__(self, history_size: int = 5):
        self.frame_history = deque(maxlen=history_size)
        self.flow_history = deque(maxlen=history_size)

    def add_frame(self, frame: np.ndarray, flow: Optional[np.ndarray] = None):
        """添加帧到历史"""
        self.frame_history.append(frame)
        if flow is not None:
            self.flow_history.append(flow)

    def fuse(self, new_frame: np.ndarray, confidence: float = 1.0) -> np.ndarray:
        """时空融合"""
        if not self.frame_history:
            return new_frame

        recent_frame = self.frame_history[-1]

        diff = cv2.absdiff(new_frame, recent_frame)
        diff_mean = np.mean(diff)

        if diff_mean > 30 and confidence < 0.7:
            alpha = 0.3
        elif diff_mean < 10:
            alpha = 0.8
        else:
            alpha = 0.6

        fused = cv2.addWeighted(new_frame, alpha, recent_frame, 1 - alpha, 0)

        return fused
