# -*- coding: utf-8 -*-
"""
形状聚合器 - 将色块聚合为形状
"""
from common.L3_0_base import BaseModule
from common.L1_0_definitions.brand import get_logger

import numpy as np
from collections import deque
from typing import List, Set, Optional, Dict, Tuple
from common.L4_0_engines.vision.shape_aggregation.models import LayerBlock, LayerType
import logging
_logger = logging.getLogger(__name__)


class ShapeAggregator(BaseModule):
    """形状聚合器"""

    def __init__(self, grid_size: int = 8):
        self.grid_size = grid_size

    def aggregate(self, layers: Dict[LayerType, List[LayerBlock]],
                  layer_type: Optional[LayerType] = None) -> List:
        """将色块聚合为形状

        使用连通区域分析将相邻的色块聚合为完整形状
        """

        shapes = []
        processed_blocks = set()

        if layer_type:
            blocks_to_process = layers.get(layer_type, [])
        else:
            blocks_to_process = []
            for layer_blocks in layers.values():
                blocks_to_process.extend(layer_blocks)

        blocks_to_process.sort(key=lambda b: b.z_index)

        for block in blocks_to_process:
            if block.block_id in processed_blocks:
                continue

            connected_blocks = self._find_connected_blocks(
                block, blocks_to_process, processed_blocks)

            if len(connected_blocks) < 2:
                processed_blocks.add(block.block_id)
                continue

            shape = self._create_shape_from_blocks(
                connected_blocks, len(shapes))
            shapes.append(shape)

            for b in connected_blocks:
                processed_blocks.add(b.block_id)

        return shapes

    def _find_connected_blocks(self, start_block: LayerBlock,
                               all_blocks: List[LayerBlock],
                               processed: Set[str]) -> List[LayerBlock]:
        """使用BFS查找连通的色块"""
        connected = []
        queue = deque([start_block])
        visited = {start_block.block_id}

        while queue:
            current = queue.popleft()
            connected.append(current)

            current_center = current.get_center()
            for block in all_blocks:
                if block.block_id in visited or block.block_id in processed:
                    continue

                block_center = block.get_center()
                distance = np.sqrt(
                    (current_center[0] - block_center[0])**2 +
                    (current_center[1] - block_center[1])**2
                )

                if distance < self.grid_size * 1.5 and self._colors_similar(current.color, block.color):
                    visited.add(block.block_id)
                    queue.append(block)

        return connected

    def _colors_similar(self, color1: Tuple[int, int, int],
                        color2: Tuple[int, int, int], threshold: int = 30) -> bool:
        """判断两种颜色是否相似"""
        diff = sum(abs(c1 - c2) for c1, c2 in zip(color1, color2))
        return diff < threshold * 3

    def _create_shape_from_blocks(self, blocks: List[LayerBlock], shape_idx: int):
        """从色块集合创建形状"""
        # [修复 2026-08-17 懒加载死引用] .shape_models 无实现 → 真实落点
        from common.L1_0_definitions.types.vision.shape.shape_models import Shape

        x_coords = []
        y_coords = []

        for block in blocks:
            (x1, y1), (x2, y2), _, _ = block.corners
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])

        bounding_box = (min(x_coords), min(y_coords),
                        max(x_coords), max(y_coords))

        centroid = (
            (bounding_box[0] + bounding_box[2]) / 2,
            (bounding_box[1] + bounding_box[3]) / 2
        )

        category, confidence = self._recognize_shape_category(
            blocks, bounding_box)

        contour = self._extract_contour(blocks, bounding_box)

        label = self._generate_label(category, blocks)

        return Shape(
            shape_id=f"shape_{shape_idx}",
            category=category,
            blocks=blocks,
            bounding_box=bounding_box,
            contour=contour,
            centroid=centroid,
            confidence=confidence,
            label=label
        )

    def _recognize_shape_category(self, blocks: List[LayerBlock],
                                  bounding_box: Tuple[int, int, int, int]) -> Tuple:
        """识别形状类别"""
        # [修复 2026-08-17 懒加载死引用] .shape_models 无实现 → 真实落点
        from common.L1_0_definitions.types.vision.shape.shape_models import ShapeCategory

        x1, y1, x2, y2 = bounding_box
        width = x2 - x1
        height = y2 - y1

        aspect_ratio = width / max(height, 1)

        total_block_area = sum(b.get_area() for b in blocks)
        bounding_area = width * height
        coverage = total_block_area / bounding_area if bounding_area > 0 else 0

        if 0.8 < aspect_ratio < 1.2 and coverage > 0.7:
            if len(blocks) > 10:
                return ShapeCategory.CHARACTER, 0.85
            else:
                return ShapeCategory.OBJECT, 0.7

        elif aspect_ratio > 2.0 or aspect_ratio < 0.5:
            return ShapeCategory.POLYGON, 0.6

        elif coverage < 0.5:
            return ShapeCategory.POLYGON, 0.5

        else:
            return ShapeCategory.OBJECT, 0.75

    def _extract_contour(self, blocks: List[LayerBlock],
                         bounding_box: Tuple[int, int, int, int]):
        """提取形状轮廓"""
        try:
            import cv2
            x1, y1, x2, y2 = bounding_box
            width = x2 - x1
            height = y2 - y1

            mask = np.zeros((height, width), dtype=np.uint8)

            for block in blocks:
                (bx1, by1), (bx2, by2), _, _ = block.corners
                mask[by1 - y1:by2 - y1, bx1 - x1:bx2 - x1] = 255

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                return largest_contour

            return None
        except Exception as e:
            _logger.debug("_extract_contour 执行失败: %s", e)
            import traceback; import logging
            get_logger("shape").debug('返回None: %s', traceback.format_exc()[-120:])
            return None

    def _generate_label(self, category, blocks: List[LayerBlock]) -> str:
        """生成形状标签"""
        # [修复 2026-08-17 懒加载死引用] .shape_models 无实现 → 真实落点
        from common.L1_0_definitions.types.vision.shape.shape_models import ShapeCategory

        if category == ShapeCategory.CHARACTER:
            return self._guess_character_label(blocks)
        elif category == ShapeCategory.OBJECT:
            return self._guess_object_label(blocks)
        else:
            return category.value

    def _guess_character_label(self, blocks: List[LayerBlock]) -> str:
        """猜测角色标签"""
        colors = [b.color for b in blocks]
        avg_color = tuple(
            int(sum(c[i] for c in colors) / len(colors)) for i in range(3))

        if avg_color[0] > 150 and avg_color[1] < 100 and avg_color[2] < 100:
            return "mario"
        elif avg_color[2] > 150 and avg_color[0] < 100:
            return "character_blue"
        else:
            return "character"

    def _guess_object_label(self, blocks: List[LayerBlock]) -> str:
        """猜测物体标签"""
        colors = [b.color for b in blocks]
        avg_color = tuple(
            int(sum(c[i] for c in colors) / len(colors)) for i in range(3))

        if avg_color[1] > 150:
            return "pipe"
        elif avg_color[0] > 200 and avg_color[1] > 200:
            return "coin"
        elif avg_color[0] > 150 and avg_color[1] > 100:
            return "block"
        else:
            return "object"
