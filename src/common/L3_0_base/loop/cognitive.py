# -*- coding: utf-8 -*-
"""认知闭环基类 — L3 层统一接口"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule


class UnifiedCognitiveLoopCognitive(BaseModule):
    """统一认知闭环基类

    天道统一认知闭环接口:
    IMAGINE → DRAW → CHECK → (偏离?) CORRECT → IMAGINE
    """

    def __init__(self, name: str = "UnifiedCognitiveLoop"):
        super().__init__(name=name)

    @abstractmethod
    def imagine(self) -> Any:
        """世界模型内部推演"""
        ...

    @abstractmethod
    def draw(self, intent: Any) -> Any:
        """通过虚拟屏执行操作"""
        ...

    @abstractmethod
    def check(self, expected: Any, actual: Any) -> Any:
        """比对预测与实际"""
        ...

    @abstractmethod
    def correct(self, deviation: Any) -> Any:
        """纠正偏离"""
        ...


__all__ = []
