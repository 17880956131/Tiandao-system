# -*- coding: utf-8 -*-
"""Farneback光流算法实现"""

import numpy as np
import cv2
from common.L3_0_base import BaseModule


class Farneback(BaseModule):
    """Farneback光流算法实现"""

    def __init__(self, poly_n=5, device="cpu"):
        """初始化Farneback算法

        Args:
          poly_n: 多项式度
          device: 设备
        """
        self.poly_n = poly_n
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

        # 使用Farneback算法计算稠密光流
        flow = cv2.calcOpticalFlowFarneback(
            frame1_gray, frame2_gray, None,
            0.5, 3, 15, 3, self.poly_n, 1.2, 0
        )

        return flow
