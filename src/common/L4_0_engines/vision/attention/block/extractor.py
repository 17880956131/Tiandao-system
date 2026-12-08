# -*- coding: utf-8 -*-
"""
注意力色块提取器 - 从光流场中提取注意力色块
"""

import numpy as np
from typing import List
from ..models import AttentionBlock, AttentionLevel, MotionPattern
from ...motion_analyzer import MotionAnalyzer
from common.L3_0_base import BaseModule


class AttentionBlockExtractor(BaseModule):
    """注意力色块提取器"""

    def __init__(self, grid_size: int = 16):
        self.grid_size = grid_size
        self.analyzer = MotionAnalyzer()

    def extract(self, frame: np.ndarray, flow: np.ndarray) -> List[AttentionBlock]:
        """从光流场中提取注意力色块"""
        height, width = frame.shape[:2]

        grid_h = (height + self.grid_size - 1) // self.grid_size
        grid_w = (width + self.grid_size - 1) // self.grid_size

        attention_blocks = []
        block_id = 0

        for i in range(grid_h):
            for j in range(grid_w):
                x1 = j * self.grid_size
                y1 = i * self.grid_size
                x2 = min((j + 1) * self.grid_size, width)
                y2 = min((i + 1) * self.grid_size, height)

                corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))

                flow_region = flow[y1:y2, x1:x2]
                image_region = frame[y1:y2, x1:x2]

                motion_vector, motion_pattern = self.analyzer.analyze_motion(
                    flow_region)
                avg_color = tuple(int(c) for c in np.mean(
                    image_region, axis=(0, 1))[::-1])

                attention_level, weight = self.analyzer.compute_attention(
                    flow_region, motion_pattern)
                confidence = self.analyzer.compute_confidence(flow_region)

                attention_block = AttentionBlock(
                    corners=corners,
                    color=avg_color,
                    block_id=f"block_{block_id}",
                    attention_level=attention_level,
                    motion_pattern=motion_pattern,
                    motion_vector=motion_vector,
                    confidence=confidence,
                    weight=weight
                )

                attention_blocks.append(attention_block)
                block_id += 1

        return attention_blocks

    def compute_focused_flow(self, flow: np.ndarray,
                             attention_blocks: List[AttentionBlock]) -> np.ndarray:
        """计算注意力加权的聚焦光流"""
        height, width = flow.shape[:2]
        focused_flow = flow.copy()

        weight_map = np.ones((height, width), dtype=np.float32)

        for block in attention_blocks:
            (x1, y1), (x2, y2), _, _ = block.corners
            weight_map[y1:y2, x1:x2] = block.weight

        focused_flow[..., 0] *= weight_map
        focused_flow[..., 1] *= weight_map

        return focused_flow

    def generate_summary(self, attention_blocks: List[AttentionBlock]) -> dict:
        """生成运动总结"""

        pattern_counts = {p.value: 0 for p in MotionPattern}
        attention_counts = {l.value: 0 for l in AttentionLevel}

        total_vx, total_vy = 0.0, 0.0
        high_attention_blocks = [b for b in attention_blocks
                                 if b.attention_level in [AttentionLevel.HIGH, AttentionLevel.CRITICAL]]

        for block in attention_blocks:
            pattern_counts[block.motion_pattern.value] += 1
            attention_counts[block.attention_level.value] += 1

            if block.attention_level in [AttentionLevel.HIGH, AttentionLevel.CRITICAL]:
                total_vx += block.motion_vector[0] * block.weight
                total_vy += block.motion_vector[1] * block.weight

        num_high = len(high_attention_blocks)
        if num_high > 0:
            avg_motion_vector = (total_vx / num_high, total_vy / num_high)
        else:
            avg_motion_vector = (0.0, 0.0)

        dominant_pattern = max(pattern_counts, key=pattern_counts.get)

        return {
            'total_blocks': len(attention_blocks),
            'high_attention_blocks': num_high,
            'pattern_distribution': pattern_counts,
            'attention_distribution': attention_counts,
            'dominant_motion_pattern': dominant_pattern,
            'average_motion_vector': avg_motion_vector,
            'critical_regions': [b.block_id for b in attention_blocks
                                 if b.attention_level == AttentionLevel.CRITICAL]
        }
