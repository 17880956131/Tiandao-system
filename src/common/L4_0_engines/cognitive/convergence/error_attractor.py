# -*- coding: utf-8 -*-
"""
天道系统 — 错误吸引子检测器
================================================
ErrorAttractorDetector: 检测是否进入错误吸引子（状态来回震荡）

P347 Loop Transformer 自适应迭代专项
创建时间：2026-09-20

功能：
- 检测状态是否在两个值之间来回跳变
- 如果是，则认为进入了错误吸引子
- 应该停止迭代并重置
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

_logger = logging.getLogger("ErrorAttractorDetector")


class ErrorAttractorDetector:
    """错误吸引子检测器

    检测迭代是否进入了错误吸引子（状态来回震荡，不收敛也不发散）。

    典型场景：
    - 梯度震荡：loss 在两个值之间来回跳
    - 状态来回：hidden 在两个状态之间切换
    - 死循环：迭代很多次但没有进展

    使用方法：
        detector = ErrorAttractorDetector(oscillation_threshold=0.1)
        states = []
        for i in range(max_iter):
            hidden = deep_transformer(hidden)
            states.append(hidden)
            if detector.is_in_error_attractor(states[-5:]):
                print("进入错误吸引子，停止迭代")
                break
    """

    def __init__(
        self,
        oscillation_threshold: float = 0.1,
        history_size: int = 5,
    ):
        """初始化错误吸引子检测器

        Args:
            oscillation_threshold: 震荡检测阈值，状态差大于此值但方向来回则认为震荡
            history_size: 历史状态窗口大小
        """
        self.oscillation_threshold = oscillation_threshold
        self.history_size = history_size

    def is_in_error_attractor(self, states: List[torch.Tensor]) -> bool:
        """检测是否进入错误吸引子

        Args:
            states: 最近N次的状态列表

        Returns:
            True 如果进入错误吸引子，False 否则
        """
        if len(states) < 3:
            return False

        # 取最近的 history_size 个状态
        recent = states[-self.history_size:]
        if len(recent) < 3:
            return False

        # 计算连续两次的状态差方向
        diffs = []
        for i in range(1, len(recent)):
            diff = torch.norm(recent[i] - recent[i - 1])
            diffs.append(float(diff.item()))

        # 检测是否来回震荡：
        # 模式：大 → 小 → 大 → 小 ...
        # 即差异方向交替变化
        if len(diffs) < 4:
            return False

        # 检测差异是否有交替模式
        # 大的差异和小的差异交替出现
        large_diffs = [d > self.oscillation_threshold for d in diffs]
        
        # 检查是否有交替模式：大 → 小 → 大 → 小
        alternating = True
        for i in range(1, len(large_diffs)):
            if large_diffs[i] == large_diffs[i - 1]:
                alternating = False
                break

        if alternating:
            _logger.debug(
                "[ErrorAttractorDetector] 检测到震荡模式: diffs=%s",
                [f"{d:.4f}" for d in diffs],
            )

        return alternating

    def get_oscillation_score(self, states: List[torch.Tensor]) -> float:
        """获取震荡分数（0-1，越高越震荡）

        Args:
            states: 状态列表

        Returns:
            震荡分数
        """
        if len(states) < 2:
            return 0.0

        recent = states[-self.history_size:]
        diffs = []
        for i in range(1, len(recent)):
            diff = torch.norm(recent[i] - recent[i - 1])
            diffs.append(float(diff.item()))

        if not diffs:
            return 0.0

        # 计算变异系数（标准差 / 均值）
        mean_diff = sum(diffs) / len(diffs)
        if mean_diff < 1e-8:
            return 0.0

        variance = sum((d - mean_diff) ** 2 for d in diffs) / len(diffs)
        std_diff = variance ** 0.5
        cv = std_diff / mean_diff

        return min(cv, 1.0)
