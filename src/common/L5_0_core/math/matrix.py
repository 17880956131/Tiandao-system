"""矩阵运算抽象接口（P714 数学内核解耦专项）。

本模块为纯抽象层，禁止 import torch / numpy。
独立的 MatrixOps ABC 便于后续按需组合（不强制继承整个 MathBackend）。
"""

from abc import ABC, abstractmethod
from typing import Any


class MatrixOps(ABC):
    """矩阵运算抽象接口。"""

    @abstractmethod
    def matmul(self, a: Any, b: Any) -> Any:
        """矩阵乘法 a @ b。"""

    @abstractmethod
    def add(self, a: Any, b: Any) -> Any:
        """逐元素加法。"""

    @abstractmethod
    def mul(self, a: Any, b: Any) -> Any:
        """逐元素乘法。"""

    @abstractmethod
    def transpose(self, a: Any, dim0: int = -1, dim1: int = -2) -> Any:
        """交换两个维度。"""

    @abstractmethod
    def reshape(self, a: Any, shape: tuple) -> Any:
        """重塑形状。"""
