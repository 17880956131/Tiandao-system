# -*- coding: utf-8 -*-
"""
认知轴基类

提炼自 TimeAxis（时间轴）和 SpatialGrid（空间轴）的共同模式：
- 轴主体：数据存储 + 模式分析 + 状态查询 + reset
- 管理器：多实例管理（创建/获取/移除/全部重置）+ 全局单例 + 懒创建函数
"""

import numpy as np
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod


class BaseCognitiveAxis(ABC):
    """认知轴基类 — 时间轴/空间轴等的共同抽象

    子类需实现：
    - _analyze_patterns_core: 具体模式分析逻辑
    - reset: 重置轴状态
    - get_status: 获取轴状态
    """

    def __init__(self, name: str = "axis"):
        self.name = name

    @abstractmethod
    def reset(self) -> None:
        """重置轴状态"""
        ...

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """获取轴状态"""
        ...

    def analyze_patterns(self, **kwargs) -> Dict[str, Any]:
        """模式分析（统一结构返回）

        返回结构:
          - pattern_detected: bool
          - pattern_type: str
          - confidence: float
          - (子类可扩展其他字段)
        """
        return self._analyze_patterns_core(**kwargs)

    @abstractmethod
    def _analyze_patterns_core(self, **kwargs) -> Dict[str, Any]:
        """模式分析具体实现，子类覆盖"""
        ...

    def _classify_pattern_by_std(
        self,
        mean_std: float,
        low_label: str,
        mid_label: str,
        high_label: str,
        low_threshold: float = 0.1,
        mid_threshold: float = 0.3,
    ) -> tuple:
        """按标准差分类模式的通用工具

        Returns:
            (pattern_type, confidence)
        """
        if mean_std < low_threshold:
            return low_label, 1.0 - mean_std * 10
        elif mean_std < mid_threshold:
            return mid_label, 0.7 - mean_std
        else:
            return high_label, max(0.1, 0.5 - mean_std * 0.5)


class BaseCognitiveAxisManager:
    """认知轴管理器基类 — 多实例管理的共同抽象

    支持：创建、获取、移除、枚举、全部重置

    子类需实现：
    - _create_instance: 创建具体轴实例
    - _get_instance_type: 获取轴类型名称（用于错误消息）
    """

    def __init__(self):
        self._instances: Dict[str, BaseCognitiveAxis] = {}

    @abstractmethod
    def _create_instance(self, name: str, **kwargs) -> BaseCognitiveAxis:
        """创建具体轴实例，子类覆盖"""
        ...

    @abstractmethod
    def _get_axis_type_name(self) -> str:
        """获取轴类型名称，子类覆盖"""
        ...

    def create(self, name: str, **kwargs) -> BaseCognitiveAxis:
        """创建轴实例"""
        axis = self._create_instance(name, **kwargs)
        self._instances[name] = axis
        return axis

    def get(self, name: str) -> Optional[BaseCognitiveAxis]:
        """获取轴实例"""
        return self._instances.get(name)

    def remove(self, name: str) -> bool:
        """移除轴实例"""
        if name in self._instances:
            del self._instances[name]
            return True
        return False

    def get_all(self) -> Dict[str, BaseCognitiveAxis]:
        """获取所有轴实例"""
        return self._instances

    def reset_all(self) -> None:
        """重置所有轴实例"""
        for axis in self._instances.values():
            axis.reset()

    def get_or_create(self, name: str, **kwargs) -> BaseCognitiveAxis:
        """获取或创建轴实例（懒创建）"""
        if name not in self._instances:
            self.create(name, **kwargs)
        return self._instances[name]


__all__ = ['BaseCognitiveAxis', 'BaseCognitiveAxisManager']
