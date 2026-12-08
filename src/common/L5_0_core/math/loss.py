"""损失函数抽象接口（P714 数学内核解耦专项）。

本模块为纯抽象层，禁止 import torch / numpy。
"""

from abc import ABC, abstractmethod
from typing import Any


class LossOps(ABC):
    """损失函数抽象接口。"""

    @abstractmethod
    def cross_entropy(self, pred: Any, target: Any) -> Any:
        """交叉熵损失。pred: (batch, classes) logits; target: (batch,) class indices。"""

    @abstractmethod
    def mse(self, pred: Any, target: Any) -> Any:
        """均方误差。"""

    @abstractmethod
    def l1(self, pred: Any, target: Any) -> Any:
        """平均绝对误差。"""
