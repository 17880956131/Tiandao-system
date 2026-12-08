# -*- coding: utf-8 -*-
"""
图层分离器 - 将图像分离为不同图层
"""

import numpy as np
from typing import Dict, Tuple
from common.L4_0_engines.vision.shape_aggregation.models import LayerBlock, LayerType
from common.L3_0_base import BaseModule


class LayerSeparator(BaseModule):
    """图层分离器"""

    def __init__(self, grid_size: int = 8):
        self.grid_size = grid_size

    def separate(self, image: np.ndarray) -> Dict[LayerType, list]:
        """将图像分离为不同图层

        基于颜色深度和空间位置进行分层：
        - 背景层：颜色较暗、位于底层的色块
        - 中间层：颜色中等、过渡区域
        - 前景层：颜色鲜艳、位于上层的色块
        - 叠加层：小而亮的高光区域
        """
        height, width = image.shape[:2]

        grid_h = (height + self.grid_size - 1) // self.grid_size
        grid_w = (width + self.grid_size - 1) // self.grid_size

        layers = {
            LayerType.BACKGROUND: [],
            LayerType.MIDDLE: [],
            LayerType.FOREGROUND: [],
            LayerType.OVERLAY: []
        }

        block_id = 0

        for i in range(grid_h):
            for j in range(grid_w):
                x1 = j * self.grid_size
                y1 = i * self.grid_size
                x2 = min((j + 1) * self.grid_size, width)
                y2 = min((i + 1) * self.grid_size, height)

                corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
                region = image[y1:y2, x1:x2]

                avg_color = np.mean(region, axis=(0, 1))
                color_tuple = tuple(int(c) for c in avg_color[::-1])

                brightness = np.mean(avg_color) / 255.0

                max_val = np.max(avg_color)
                min_val = np.min(avg_color)
                saturation = (max_val - min_val) / \
                    max_val if max_val != 0 else 0.0

                layer_type, z_index = self._classify_layer(
                    brightness, saturation, y1 / height)

                block = LayerBlock(
                    corners=corners,
                    color=color_tuple,
                    layer_type=layer_type,
                    block_id=f"block_{block_id}",
                    z_index=z_index
                )

                layers[layer_type].append(block)
                block_id += 1

        return layers

    def _classify_layer(self, brightness: float, saturation: float,
                        vertical_pos: float) -> Tuple[LayerType, int]:
        """根据特征分类图层"""
        if brightness > 0.9 and saturation > 0.7:
            return LayerType.OVERLAY, 3

        if brightness > 0.5 and saturation > 0.3 and vertical_pos < 0.7:
            return LayerType.FOREGROUND, 2

        if brightness > 0.3 and brightness < 0.8:
            return LayerType.MIDDLE, 1

        return LayerType.BACKGROUND, 0
