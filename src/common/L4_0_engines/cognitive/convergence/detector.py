# -*- coding: utf-8 -*-
"""
天道系统 — 收敛检测器
================================================
ConvergenceDetector: 检测隐藏状态是否收敛

P347 Loop Transformer 自适应迭代专项
创建时间：2026-09-20

功能：
- 计算连续两次迭代的状态差
- 差小于阈值则认为收敛
- 使用滑动窗口，连续N次都小于阈值才算收敛
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

_logger = logging.getLogger("ConvergenceDetector")


class ConvergenceDetector:
    """收敛检测器

    检测隐藏状态是否已经收敛（变化很小）。

    使用方法：
        detector = ConvergenceDetector(threshold=0.01, window_size=3)
        for i in range(max_iter):
            hidden = deep_transformer(hidden)
            if detector.is_converged(hidden):
                print(f"第{i}次迭代后收敛")
                break
    """

    def __init__(
        self,
        threshold: float = 0.01,
        window_size: int = 3,
        normalize_by_size: bool = True,
    ):
        """初始化收敛检测器

        Args:
            threshold: 收敛阈值，状态差小于此值则认为收敛
            window_size: 滑动窗口大小，连续N次都小于阈值才算收敛
            normalize_by_size: 是否按张量大小归一化（避免大张量差绝对值大）
        """
        self.threshold = threshold
        self.window_size = window_size
        self.normalize_by_size = normalize_by_size
        self._diff_history: List[float] = []
        self._prev_state: Optional[torch.Tensor] = None

    def is_converged(self, current_state: torch.Tensor) -> bool:
        """检测当前状态是否收敛

        Args:
            current_state: 当前隐藏状态张量

        Returns:
            True 如果已经收敛，False 否则
        """
        if self._prev_state is None:
            self._prev_state = current_state.detach()
            return False

        # 计算状态差
        diff = torch.norm(current_state.detach() - self._prev_state)
        
        # 按张量大小归一化
        if self.normalize_by_size:
            diff = diff / max(current_state.numel(), 1)

        diff_val = float(diff.item())
        self._diff_history.append(diff_val)

        # 保持窗口大小
        if len(self._diff_history) > self.window_size:
            self._diff_history = self._diff_history[-self.window_size:]

        # 更新上一状态
        self._prev_state = current_state.detach()

        # 检查是否连续 window_size 次都小于阈值
        if len(self._diff_history) < self.window_size:
            return False

        all_converged = all(d < self.threshold for d in self._diff_history)
        if all_converged:
            _logger.debug(
                "[ConvergenceDetector] 已收敛: 最近%d次差异=%.6f, 阈值=%.6f",
                self.window_size,
                sum(self._diff_history) / len(self._diff_history),
                self.threshold,
            )

        return all_converged

    def reset(self) -> None:
        """重置检测器状态"""
        self._diff_history = []
        self._prev_state = None

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "threshold": self.threshold,
            "window_size": self.window_size,
            "history_length": len(self._diff_history),
            "recent_diff": self._diff_history[-1] if self._diff_history else None,
            "avg_diff": sum(self._diff_history) / len(self._diff_history) if self._diff_history else None,
        }
