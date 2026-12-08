"""激活函数抽象接口（P714 数学内核解耦专项）。

本模块为纯抽象层，禁止 import torch / numpy。
"""

from abc import ABC, abstractmethod
from typing import Any


class ActivationOps(ABC):
    """激活函数抽象接口。"""

    @abstractmethod
    def relu(self, x: Any) -> Any:
        """ReLU: max(0, x)。"""

    @abstractmethod
    def sigmoid(self, x: Any) -> Any:
        """Sigmoid。"""

    @abstractmethod
    def softmax(self, x: Any, axis: int = -1) -> Any:
        """Softmax（数值稳定：减去 max 后再 exp/sum）。"""

    @abstractmethod
    def tanh(self, x: Any) -> Any:
        """双曲正切。"""
