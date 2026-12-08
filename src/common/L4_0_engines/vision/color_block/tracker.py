# -*- coding: utf-8 -*-
"""
色块跟踪器 - 追踪色块运动
"""

from typing import Tuple, Optional, List, Dict
from common.L1_0_definitions.types.world.model.color.block.types import (
    CornerColorBlock as ColorBlock,
    ColorBlockMotion
)
from common.L3_0_base import BaseModule


class BlockTracker(BaseModule):
    """色块跟踪器"""

    def __init__(self):
        self.block_history: List[Dict[str, List[ColorBlock]]] = []

    def track_blocks(self, blocks_t0: List[ColorBlock], blocks_t1: List[ColorBlock]) -> List[ColorBlockMotion]:
        """追踪色块运动

        Args:
            blocks_t0: t时刻的色块
            blocks_t1: t+1时刻的色块

        Returns:
            色块运动状态列表
        """
        motions = []

        block_map_t0 = {b.block_id: b for b in blocks_t0}
        block_map_t1 = {b.block_id: b for b in blocks_t1}

        for block_id, block_t1 in block_map_t1.items():
            if block_id not in block_map_t0:
                continue

            matched_block_t0 = block_map_t0[block_id]

            center_t0 = self._get_block_center(matched_block_t0)
            center_t1 = self._get_block_center(block_t1)

            dx = center_t1[0] - center_t0[0]
            dy = center_t1[1] - center_t0[1]

            dt = block_t1.timestamp - matched_block_t0.timestamp
            if dt <= 0:
                dt = 1.0

            vx = dx / dt
            vy = dy / dt

            ax, ay = 0.0, 0.0

            color_change = tuple(
                float(block_t1.color[i] - matched_block_t0.color[i])
                for i in range(3)
            )

            motion = ColorBlockMotion(
                block_id=block_t1.block_id,
                timestamp=block_t1.timestamp,
                position_delta=(dx, dy),
                velocity=(vx, vy),
                acceleration=(ax, ay),
                color_change=color_change
            )
            motions.append(motion)

        return motions

    def track_blocks_by_matching(self, blocks_t0: List[ColorBlock], blocks_t1: List[ColorBlock]) -> List[ColorBlockMotion]:
        """通过匹配跟踪色块（当没有稳定ID时）

        Args:
            blocks_t0: t时刻的色块
            blocks_t1: t+1时刻的色块

        Returns:
            色块运动状态列表
        """
        motions = []

        for block_t1 in blocks_t1:
            matched_block_t0 = self._find_matching_block(block_t1, blocks_t0)
            if matched_block_t0 is None:
                continue

            center_t0 = self._get_block_center(matched_block_t0)
            center_t1 = self._get_block_center(block_t1)

            dx = center_t1[0] - center_t0[0]
            dy = center_t1[1] - center_t0[1]

            dt = block_t1.timestamp - matched_block_t0.timestamp
            if dt <= 0:
                dt = 1.0

            vx = dx / dt
            vy = dy / dt

            ax, ay = 0.0, 0.0

            color_change = tuple(
                float(block_t1.color[i] - matched_block_t0.color[i])
                for i in range(3)
            )

            motion = ColorBlockMotion(
                block_id=block_t1.block_id,
                timestamp=block_t1.timestamp,
                position_delta=(dx, dy),
                velocity=(vx, vy),
                acceleration=(ax, ay),
                color_change=color_change
            )
            motions.append(motion)

        return motions

    def _find_matching_block(self, target: ColorBlock, candidates: List[ColorBlock]) -> Optional[ColorBlock]:
        """找到最匹配的色块"""
        if not candidates:
            return None

        target_center = self._get_block_center(target)
        min_distance = float('inf')
        best_match = None

        for candidate in candidates:
            candidate_center = self._get_block_center(candidate)
            distance = self._distance(target_center, candidate_center)

            if distance < min_distance:
                min_distance = distance
                best_match = candidate

        return best_match

    def _get_block_center(self, block: ColorBlock) -> Tuple[float, float]:
        """计算色块中心点"""
        (x1, y1), (x2, y2), _, _ = block.corners
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def _distance(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """计算两点距离"""
        return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5

    def add_frame_blocks(self, timestamp: float, blocks: List[ColorBlock]):
        """添加一帧的色块数据"""
        self.block_history.append({
            'timestamp': timestamp,
            'blocks': blocks
        })

    def get_block_history(self, block_id: str) -> List[ColorBlock]:
        """获取特定色块的历史"""
        history = []
        for frame_data in self.block_history:
            for block in frame_data['blocks']:
                if block.block_id == block_id:
                    history.append(block)
                    break
        return history
