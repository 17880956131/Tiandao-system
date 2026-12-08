# -*- coding: utf-8 -*-
"""色块编码光流体世界模型 - 统一门面

实现基于色块的时空表示系统：
1. 4个空间坐标表示色块大小（矩形角点）
2. 颜色编码表示位置属性
3. 时间坐标 + 运动向量表达动态变化
"""

import numpy as np
import cv2
from typing import Tuple, List, Dict, Any

from common.L1_0_definitions.types.vision.color.color_types import (
    ColorSpace,
    CornerColorBlock as ColorBlock,
    ColorBlockMotion
)
from common.L4_0_engines.vision.color_block.segmenter import BlockSegmenterL414 as BlockSegmenter
from common.L4_0_engines.vision.color_block.tracker import BlockTracker
from common.L4_0_engines.vision.spatio_temporal.evolution import SpatioTemporalEvolution
from common.L3_0_base import BaseModule


class ColorBlockFlowProcessor(BaseModule):
    """色块级光流处理器 - 统一门面

    核心思想：
    1. 将图像分割为超像素色块
    2. 每个色块用4个角点坐标表示空间位置和大小
    3. 颜色编码作为位置属性的补充表达
    4. 通过时间序列追踪色块的运动向量
    5. 将时间坐标和运动向量映射回空间坐标
    """

    def __init__(self, grid_size: int = 16, color_space: ColorSpace = ColorSpace.RGB):
        """
        Args:
            grid_size: 网格大小，用于均匀分割图像
            color_space: 颜色空间类型
        """
        self.grid_size = grid_size
        self.color_space = color_space

        self.segmenter = BlockSegmenter(grid_size, color_space)
        self.tracker = BlockTracker()
        self.evolution = SpatioTemporalEvolution()

    def segment_into_blocks(self, image: np.ndarray) -> List[ColorBlock]:
        """将图像分割为色块

        Args:
            image: 输入图像

        Returns:
            色块列表
        """
        return self.segmenter.segment_into_blocks(image)

    def segment_into_color_regions(self, image: np.ndarray) -> List[ColorBlock]:
        """基于颜色聚类将图像分割为色块区域

        Args:
            image: 输入图像

        Returns:
            色块列表
        """
        return self.segmenter.segment_into_color_regions(image)

    def track_blocks(self, blocks_t0: List[ColorBlock], blocks_t1: List[ColorBlock]) -> List[ColorBlockMotion]:
        """追踪色块运动

        Args:
            blocks_t0: t时刻的色块
            blocks_t1: t+1时刻的色块

        Returns:
            色块运动状态列表
        """
        return self.tracker.track_blocks(blocks_t0, blocks_t1)

    def track_blocks_by_matching(self, blocks_t0: List[ColorBlock], blocks_t1: List[ColorBlock]) -> List[ColorBlockMotion]:
        """通过匹配跟踪色块（当没有稳定ID时）

        Args:
            blocks_t0: t时刻的色块
            blocks_t1: t+1时刻的色块

        Returns:
            色块运动状态列表
        """
        return self.tracker.track_blocks_by_matching(blocks_t0, blocks_t1)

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
        return self.evolution.compute_spatial_projection(motion, time_offset)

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
        return self.evolution.compute_color_evolution(block, motion, time_offset)

    def process_frame_sequence(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """处理帧序列，计算完整的时空演化

        Args:
            frames: 帧序列

        Returns:
            处理结果
        """
        results = {
            'blocks': [],
            'motions': [],
            'spatial_projections': [],
            'color_evolutions': []
        }

        if not frames:
            return results

        blocks_t0 = self.segment_into_blocks(frames[0])
        results['blocks'].append({
            'timestamp': blocks_t0[0].timestamp if blocks_t0 else 0.0,
            'blocks': blocks_t0
        })

        for i in range(1, len(frames)):
            blocks_t1 = self.segment_into_blocks(frames[i])
            results['blocks'].append({
                'timestamp': blocks_t1[0].timestamp if blocks_t1 else 0.0,
                'blocks': blocks_t1
            })

            motions = self.track_blocks(blocks_t0, blocks_t1)
            results['motions'].append({
                'timestamp': blocks_t1[0].timestamp if blocks_t1 else 0.0,
                'motions': motions
            })

            projections = []
            color_evolutions = []

            for motion in motions:
                block = next(
                    (b for b in blocks_t1 if b.block_id == motion.block_id), None)
                if block:
                    proj = self.compute_spatial_projection(
                        motion, time_offset=1.0)
                    projections.append({
                        'block_id': motion.block_id,
                        'predicted_position': proj
                    })

                    color_evo = self.compute_color_evolution(
                        block, motion, time_offset=1.0)
                    color_evolutions.append({
                        'block_id': motion.block_id,
                        'evolved_color': color_evo
                    })

            results['spatial_projections'].append({
                'timestamp': blocks_t1[0].timestamp if blocks_t1 else 0.0,
                'projections': projections
            })

            results['color_evolutions'].append({
                'timestamp': blocks_t1[0].timestamp if blocks_t1 else 0.0,
                'color_evolutions': color_evolutions
            })

            blocks_t0 = blocks_t1

        return results

    def reconstruct_from_blocks(self, blocks: List[ColorBlock],
                                width: int, height: int) -> np.ndarray:
        """从色块重建图像

        Args:
            blocks: 色块列表
            width: 目标宽度
            height: 目标高度

        Returns:
            重建的图像
        """
        image = np.zeros((height, width, 3), dtype=np.uint8)

        for block in blocks:
            (x1, y1), (x2, y2), (x3, y3), (x4, y4) = block.corners

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))

            color_bgr = block.color[::-1]
            image[y1:y2, x1:x2] = color_bgr

        return image

    def visualize_blocks(self, image: np.ndarray,
                         blocks: List[ColorBlock],
                         show_ids: bool = True) -> np.ndarray:
        """可视化色块

        Args:
            image: 原始图像
            blocks: 色块列表
            show_ids: 是否显示色块ID

        Returns:
            可视化图像
        """
        result = image.copy()

        for block in blocks:
            (x1, y1), (x2, y2), (x3, y3), (x4, y4) = block.corners

            pts = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], np.int32)
            pts = pts.reshape((-1, 1, 2))

            color_bgr = block.color[::-1]
            cv2.polylines(result, [pts], True, color_bgr, 2)

            if show_ids:
                center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                cv2.putText(result, block.block_id[-6:], center,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

        return result

    def visualize_flow(self, image: np.ndarray,
                       blocks_t0: List[ColorBlock],
                       motions: List[ColorBlockMotion]) -> np.ndarray:
        """可视化光流

        Args:
            image: 原始图像
            blocks_t0: t时刻的色块
            motions: 运动状态

        Returns:
            可视化图像
        """
        return self.evolution.visualize_projection(image, blocks_t0, motions)


def create_color_block_flow_processor(grid_size: int = 16) -> ColorBlockFlowProcessor:
    """创建色块流处理器"""
    return ColorBlockFlowProcessor(grid_size=grid_size)
