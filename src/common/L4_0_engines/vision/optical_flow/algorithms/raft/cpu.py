# -*- coding: utf-8 -*-
"""RAFT光流算法CPU实现"""

import numpy as np
import cv2
from common.L3_0_base import BaseModule


class RAFT_CPU(BaseModule):
    """RAFT光流算法CPU实现(回退方案)"""

    def __init__(self, num_iterations=20):
        """初始化RAFT CPU实现

        Args:
          num_iterations: 迭代次数
        """
        self.num_iterations = num_iterations

    def compute(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """计算光流(使用Farneback作为回退)

        Args:
          frame1: 第一帧图像
          frame2: 第二帧图像

        Returns:
          光流场 (H, W, 2)
        """
        # 转换为灰度图像
        frame1_gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        frame2_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 使用Farneback算法作为回退
        flow = cv2.calcOpticalFlowFarneback(
            frame1_gray, frame2_gray, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )

        return flow
