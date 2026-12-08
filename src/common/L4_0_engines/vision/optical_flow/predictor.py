# -*- coding: utf-8 -*-
"""
光流预测器 - 预测光流场
"""

import cv2
import numpy as np
from collections import deque
from typing import Optional
from common.L3_0_base import BaseModule


class OpticalFlowPredictor(BaseModule):
    """光流预测器"""

    def __init__(self):
        self.prev_frame = None
        self.prev_gray = None
        self.flow_buffer = deque(maxlen=10)

    def predict(self, frame: np.ndarray) -> np.ndarray:
        """预测光流"""
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_frame = frame
            return np.zeros((frame.shape[0], frame.shape[1], 2), dtype=np.float32)

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )

        self.flow_buffer.append(flow)
        self.prev_gray = gray
        self.prev_frame = frame

        return flow

    def get_average_flow(self) -> Optional[np.ndarray]:
        """获取平均光流（平滑噪声）"""
        if not self.flow_buffer:
            return None
        return np.mean(list(self.flow_buffer), axis=0)
