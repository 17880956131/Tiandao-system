# -*- coding: utf-8 -*-
"""进化基类 — 所有进化组件的抽象骨架

所有进化变体应继承 BaseEvolutionComponent，而非各自独立继承 BaseModule。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from common.L3_0_base import BaseModule


class BaseEvolutionComponent(BaseModule, ABC):
    """进化组件统一基类。

    提供统一接口：
      - step() 模板方法：编排 _evaluate → _select → _mutate
      - 子类实现具体进化逻辑
      - 统一的代次管理 / 适应度追踪
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, **kwargs):
        BaseModule.__init__(self)
        self._config = config or {}
        self._generation = 0
        self._best_fitness: float = float("-inf")

    @abstractmethod
    def step(self, *args, **kwargs) -> Dict[str, Any]:
        """执行一步进化 — 子类必须实现"""
        ...

    @property
    def generation(self) -> int:
        """当前代次"""
        return self._generation

    @property
    def best_fitness(self) -> float:
        """历史最佳适应度"""
        return self._best_fitness

    def _update_best(self, fitness: float) -> None:
        """更新最佳适应度"""
        if fitness > self._best_fitness:
            self._best_fitness = fitness
