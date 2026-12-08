# -*- coding: utf-8 -*-
"""
分支预测器基类与接口定义

所有分支预测器变体必须继承 BaseBranchPredictor，
所有状态离散化器必须继承 BaseStateDiscretizer。

对应规则 J：同概念先查基类 → 有则继承，无则提炼到 foundation
对应金字塔沉积：base.py 在上，variants/ 在下
"""
from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base import BaseModule


class BaseStateDiscretizer(BaseModule, ABC):
    """状态离散化器基类

    将连续高维的认知状态向量映射为离散状态ID，
    供马尔可夫链/分支预测器等符号级预测器使用。
    """

    def __init__(self, num_states: int = 256, embedding_dim: int = 64):
        super().__init__(name='StateDiscretizer')
        self.num_states = num_states
        self.embedding_dim = embedding_dim

    @abstractmethod
    def discretize(self, state_vector: np.ndarray,
                   context: Optional[Dict[str, Any]] = None) -> int:
        """将连续状态向量离散化为状态ID。

        Args:
            state_vector: 连续状态向量 (embedding_dim,)
            context: 可选上下文（如能量谱、注意力权重等）

        Returns:
            state_id: 离散状态ID (0 ~ num_states-1)
        """
        ...

    def get_state_confidence(self, state_id: int) -> float:
        """获取某个状态的置信度（可选实现）。"""
        return 0.5

    def update_centers(self, state_vector: np.ndarray, state_id: int):
        """在线更新聚类中心（可选实现）。"""
        pass


class BaseBranchPredictor(BaseModule, ABC):
    """分支预测器基类

    统一接口：predict / update / accuracy / reset
    所有变体（GShare / Markov / Tournament / ...）必须实现此接口。
    """

    def __init__(self, name: str = 'BranchPredictor'):
        super().__init__(name=name)
        self._stats = {"correct": 0, "wrong": 0, "total": 0}

    @abstractmethod
    def predict(self, branch_key: Any, context: Optional[Dict[str, Any]] = None
                ) -> Tuple[Any, float]:
        """执行预测。

        Args:
            branch_key: 分支点标识（int / str / state_id 等）
            context: 可选上下文

        Returns:
            (predicted_target, confidence)
            - predicted_target: 预测的目标状态/分支方向
            - confidence: 置信度 [0, 1]
        """
        ...

    @abstractmethod
    def update(self, branch_key: Any, actual_target: Any,
               context: Optional[Dict[str, Any]] = None):
        """用实际结果更新预测器。

        Args:
            branch_key: 分支点标识
            actual_target: 实际结果
            context: 可选上下文
        """
        ...

    def accuracy(self) -> float:
        """预测准确率。"""
        t = self._stats["total"]
        return self._stats["correct"] / max(t, 1)

    def reset(self):
        """重置预测器状态。"""
        self._stats = {"correct": 0, "wrong": 0, "total": 0}

    def _record_result(self, correct: bool):
        """记录一次预测结果（供子类调用）。"""
        self._stats["total"] += 1
        if correct:
            self._stats["correct"] += 1
        else:
            self._stats["wrong"] += 1


class BaseBranchTargetBuffer(BaseModule, ABC):
    """分支目标缓冲区 (BTB) 基类

    缓存 分支点 → 目标 的映射，带 LRU 淘汰。
    """

    def __init__(self, capacity: int = 256, name: str = 'BTB'):
        super().__init__(name=name)
        self.capacity = capacity

    @abstractmethod
    def lookup(self, branch_key: Any) -> Tuple[Optional[Any], float]:
        """查找分支目标。

        Returns:
            (target, confidence) — target 为 None 表示未命中
        """
        ...

    @abstractmethod
    def update(self, branch_key: Any, target: Any, confidence: float):
        """更新 BTB 条目。"""
        ...

    @abstractmethod
    def size(self) -> int:
        """当前条目数。"""
        ...
