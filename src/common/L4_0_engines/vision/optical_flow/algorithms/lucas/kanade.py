# -*- coding: utf-8 -*-
"""Lucas-Kanade光流算法实现"""

import numpy as np
import cv2
from common.L3_0_base import BaseModule


class LucasKanade(BaseModule):
    """Lucas-Kanade光流算法实现"""

    def __init__(self, window_size=15, device="cpu"):
        """初始化Lucas-Kanade算法

        Args:
          window_size: 窗口大小
          device: 设备
        """
        self.window_size = window_size
        self.device = device

    def compute(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """计算光流

        Args:
          frame1: 第一帧图像
          frame2: 第二帧图像

        Returns:
          光流场 (H, W, 2)
        """
        # 转换为灰度图像
        frame1_gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        frame2_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # 检测角点
        corners = cv2.goodFeaturesToTrack(
            frame1_gray, 100, 0.3, 7, blockSize=7
        )

        if corners is None:
            # 如果没有检测到角点,返回零光流
            return np.zeros((frame1_gray.shape[0], frame1_gray.shape[1], 2), dtype=np.float32)

        # 使用Lucas-Kanade算法跟踪角点
        corners_next, status, err = cv2.calcOpticalFlowPyrLK(
            frame1_gray, frame2_gray, corners, None
        )

        # 创建光流场
        flow = np.zeros(
            (frame1_gray.shape[0], frame1_gray.shape[1], 2), dtype=np.float32)

        # 填充光流场
        for i, (corner, corner_next) in enumerate(zip(corners, corners_next)):
            if status[i] == 1:
                x1, y1 = corner.ravel()
                x2, y2 = corner_next.ravel()
                flow[int(y1), int(x1)] = [x2 - x1, y2 - y1]

        return flow
