# -*- coding: utf-8 -*-
"""
运动分析器 - 分析光流场的运动特性
"""

import numpy as np
from typing import Tuple
from common.L4_0_engines.vision.attention.models import MotionPattern, AttentionLevel
from common.L3_0_base import BaseModule


class MotionAnalyzer(BaseModule):
    """运动分析器"""

    def analyze_motion(self, flow_region: np.ndarray) -> Tuple[Tuple[float, float], MotionPattern]:
        """分析色块的运动模式"""
        if flow_region.size == 0:
            return (0.0, 0.0), MotionPattern.STATIC

        avg_vx = np.mean(flow_region[..., 0])
        avg_vy = np.mean(flow_region[..., 1])

        magnitude = np.mean(
            np.sqrt(flow_region[..., 0]**2 + flow_region[..., 1]**2))

        if magnitude < 0.5:
            return (avg_vx, avg_vy), MotionPattern.STATIC

        direction_std = np.std(np.arctan2(
            flow_region[..., 1], flow_region[..., 0]))
        if direction_std < 0.3:
            return (avg_vx, avg_vy), MotionPattern.TRANSLATION

        center_x, center_y = flow_region.shape[1] // 2, flow_region.shape[0] // 2
        rotation_score = self._compute_rotation_score(
            flow_region, center_x, center_y)
        if rotation_score > 0.7:
            return (avg_vx, avg_vy), MotionPattern.ROTATION

        divergence = self._compute_divergence(flow_region)
        if abs(divergence) > 0.1:
            return (avg_vx, avg_vy), MotionPattern.SCALE

        return (avg_vx, avg_vy), MotionPattern.COMPLEX

    def _compute_rotation_score(self, flow: np.ndarray, cx: int, cy: int) -> float:
        """计算旋转得分"""
        h, w = flow.shape[:2]
        rotation_score = 0.0
        count = 0

        for y in range(h):
            for x in range(w):
                dx = x - cx
                dy = y - cy
                dist = np.sqrt(dx**2 + dy**2)
                if dist > 0:
                    ideal_vx = -dy / dist
                    ideal_vy = dx / dist

                    actual_vx = flow[y, x, 0]
                    actual_vy = flow[y, x, 1]
                    actual_mag = np.sqrt(actual_vx**2 + actual_vy**2)

                    if actual_mag > 0:
                        actual_vx /= actual_mag
                        actual_vy /= actual_mag

                        similarity = ideal_vx * actual_vx + ideal_vy * actual_vy
                        rotation_score += max(0, similarity)
                        count += 1

        return rotation_score / max(count, 1)

    def _compute_divergence(self, flow: np.ndarray) -> float:
        """计算光流散度"""
        fx = flow[..., 0]
        fy = flow[..., 1]

        dfdx = np.mean(fx[1:, :] - fx[:-1, :])
        dfdy = np.mean(fy[:, 1:] - fy[:, :-1])

        return dfdx + dfdy

    def compute_attention(self, flow_region: np.ndarray,
                          motion_pattern: MotionPattern) -> Tuple[AttentionLevel, float]:
        """计算注意力级别和权重"""
        magnitude = np.mean(
            np.sqrt(flow_region[..., 0]**2 + flow_region[..., 1]**2))

        pattern_weight = {
            MotionPattern.STATIC: 0.1,
            MotionPattern.TRANSLATION: 1.0,
            MotionPattern.ROTATION: 1.5,
            MotionPattern.SCALE: 1.2,
            MotionPattern.COMPLEX: 2.0
        }

        weight = magnitude * pattern_weight[motion_pattern]

        if weight < 0.3:
            return AttentionLevel.LOW, weight
        elif weight < 0.7:
            return AttentionLevel.MEDIUM, weight
        elif weight < 1.5:
            return AttentionLevel.HIGH, weight
        else:
            return AttentionLevel.CRITICAL, weight

    def compute_confidence(self, flow_region: np.ndarray) -> float:
        """计算置信度"""
        if flow_region.size == 0:
            return 0.0

        flow_std = np.std(flow_region)
        return 1.0 / (1.0 + flow_std)
