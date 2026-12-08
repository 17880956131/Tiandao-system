# -*- coding: utf-8 -*-
"""
色块分割器 - 将图像分割为色块
"""

import numpy as np
import cv2
import time
from typing import List
from common.L1_0_definitions.types.world.model.color.block.types import (
    CornerColorBlock as ColorBlock,
    ColorSpace
)
from common.L3_0_base import BaseModule


class BlockSegmenterL414(BaseModule):
    """色块分割器"""

    def __init__(self, grid_size: int = 16, color_space: ColorSpace = ColorSpace.RGB):
        self.grid_size = grid_size
        self.color_space = color_space

    def segment_into_blocks(self, image: np.ndarray) -> List[ColorBlock]:
        """将图像分割为色块

        Args:
            image: 输入图像

        Returns:
            色块列表
        """
        if len(image.shape) == 3:
            if image.shape[2] == 3:
                if self.color_space == ColorSpace.HSV:
                    processed = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
                elif self.color_space == ColorSpace.LAB:
                    processed = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
                else:
                    processed = image
            else:
                processed = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            processed = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        height, width = processed.shape[:2]
        blocks = []
        block_id = 0

        for y in range(0, height, self.grid_size):
            for x in range(0, width, self.grid_size):
                y2 = min(y + self.grid_size, height)
                x2 = min(x + self.grid_size, width)

                region = processed[y:y2, x:x2]
                avg_color = np.mean(region, axis=(0, 1))

                corners = (
                    (x, y),
                    (x2, y),
                    (x2, y2),
                    (x, y2)
                )

                block = ColorBlock(
                    corners=corners,
                    color=tuple(int(c) for c in avg_color),
                    color_space=self.color_space,
                    timestamp=time.time(),
                    block_id=f"block_{block_id}"
                )
                blocks.append(block)
                block_id += 1

        return blocks

    def segment_into_color_regions(self, image: np.ndarray) -> List[ColorBlock]:
        """基于颜色聚类将图像分割为色块区域

        Args:
            image: 输入图像

        Returns:
            色块列表
        """
        if len(image.shape) == 3:
            if image.shape[2] == 3:
                processed = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            else:
                processed = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            processed = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        height, width = processed.shape[:2]

        pixels = processed.reshape(-1, 3).astype(np.float32)

        criteria = (cv2.TERM_CRITERIA_EPS +
                    cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        k = 8
        _, labels, centers = cv2.kmeans(
            pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

        labels = labels.reshape(height, width)

        blocks = []
        block_id = 0

        for label_idx in range(k):
            mask = (labels == label_idx).astype(np.uint8) * 255

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if w < 2 or h < 2:
                    continue

                corners = (
                    (x, y),
                    (x + w, y),
                    (x + w, y + h),
                    (x, y + h)
                )

                center_color = centers[label_idx].astype(int)

                block = ColorBlock(
                    corners=corners,
                    color=tuple(center_color),
                    color_space=ColorSpace.HSV,
                    timestamp=time.time(),
                    block_id=f"region_{block_id}"
                )
                blocks.append(block)
                block_id += 1

        return blocks
