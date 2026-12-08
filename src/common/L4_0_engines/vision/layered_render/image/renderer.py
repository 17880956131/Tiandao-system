# -*- coding: utf-8 -*-
"""
分层图像渲染器 - 渲染分层图像
"""

import numpy as np
from common.L4_0_engines.vision.shape_aggregation.models import LayeredImage
from common.L3_0_base import BaseModule


class LayeredImageRenderer(BaseModule):
    """分层图像渲染器"""

    def render(self, layered: LayeredImage) -> np.ndarray:
        """渲染分层图像"""
        image = np.zeros((layered.height, layered.width, 3), dtype=np.uint8)

        all_blocks = []
        for layer_blocks in layered.layers.values():
            all_blocks.extend(layer_blocks)

        all_blocks.sort(key=lambda b: b.z_index)

        for block in all_blocks:
            (x1, y1), (x2, y2), _, _ = block.corners
            image[y1:y2, x1:x2] = block.color[::-1]

        return image
