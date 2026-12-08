# -*- coding: utf-8 -*-
"""
时空演化计算器 - 计算色块的时空演化
"""

import numpy as np
import cv2
from typing import Tuple, List
from common.L1_0_definitions.types.world.model.color.block.types import (
    CornerColorBlock as ColorBlock,
    ColorBlockMotion
)
from common.L3_0_base import BaseModule


class SpatioTemporalEvolution(BaseModule):
    """时空演化计算器"""

    def compute_spatial_projection(self, motion: ColorBlockMotion,
                                   time_offset: float = 0.0) -> Tuple[float, float]:
        """
        将时间坐标和运动向量投影回空间坐标

        Args:
            motion: 色块运动状态
            time_offset: 时间偏移量（预测未来或回溯过去）

        Returns:
            预测的空间坐标 (x, y)
        """
        dx_predicted = motion.position_delta[0] + \
            motion.velocity[0] * time_offset
        dy_predicted = motion.position_delta[1] + \
            motion.velocity[1] * time_offset

        return (dx_predicted, dy_predicted)

    def compute_color_evolution(self, block: ColorBlock, motion: ColorBlockMotion,
                                time_offset: float = 0.0) -> Tuple[int, int, int]:
        """
        计算颜色随时间的演化

        Args:
            block: 当前色块
            motion: 运动状态
            time_offset: 时间偏移

        Returns:
            演化后的颜色
        """
        r = int(block.color[0] + motion.color_change[0] * time_offset)
        g = int(block.color[1] + motion.color_change[1] * time_offset)
        b = int(block.color[2] + motion.color_change[2] * time_offset)

        r = max(0, min(255, r))
        g = max(0, min(255, g))
        b = max(0, min(255, b))

        return (r, g, b)

    def predict_next_frame(self, blocks: List[ColorBlock],
                           motions: List[ColorBlockMotion]) -> List[ColorBlock]:
        """预测下一帧的色块

        Args:
            blocks: 当前色块
            motions: 运动状态

        Returns:
            预测的下一帧色块
        """
        motion_map = {m.block_id: m for m in motions}
        predicted_blocks = []

        for block in blocks:
            if block.block_id not in motion_map:
                continue

            motion = motion_map[block.block_id]
            proj = self.compute_spatial_projection(motion, time_offset=1.0)
            new_color = self.compute_color_evolution(
                block, motion, time_offset=1.0)

            (x1, y1), (x2, y2), (x3, y3), (x4, y4) = block.corners
            new_corners = (
                (int(x1 + proj[0]), int(y1 + proj[1])),
                (int(x2 + proj[0]), int(y2 + proj[1])),
                (int(x3 + proj[0]), int(y3 + proj[1])),
                (int(x4 + proj[0]), int(y4 + proj[1]))
            )

            new_block = ColorBlock(
                corners=new_corners,
                color=new_color,
                color_space=block.color_space,
                timestamp=block.timestamp + 1.0,
                velocity=motion.velocity,
                block_id=block.block_id,
                label=block.label
            )
            predicted_blocks.append(new_block)

        return predicted_blocks

    def visualize_projection(self, image: np.ndarray,
                             blocks: List[ColorBlock],
                             motions: List[ColorBlockMotion]) -> np.ndarray:
        """可视化预测投影

        Args:
            image: 原始图像
            blocks: 当前色块
            motions: 运动状态

        Returns:
            可视化图像
        """
        result = image.copy()

        motion_map = {m.block_id: m for m in motions}

        for block in blocks:
            if block.block_id not in motion_map:
                continue

            motion = motion_map[block.block_id]
            center = self._get_block_center(block)
            proj = self.compute_spatial_projection(motion, time_offset=1.0)

            end_point = (int(center[0] + proj[0]), int(center[1] + proj[1]))
            cv2.arrowedLine(result, (int(center[0]), int(
                center[1])), end_point, (0, 255, 0), 2)

        return result

    def _get_block_center(self, block: ColorBlock) -> Tuple[float, float]:
        """获取色块中心"""
        (x1, y1), (x2, y2), _, _ = block.corners
        return ((x1 + x2) / 2, (y1 + y2) / 2)
