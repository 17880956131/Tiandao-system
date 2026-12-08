# -*- coding: utf-8 -*-
"""
JEPA（Joint-Embedding Predictive Architecture）编码器基类

统一5个JEPA变体的共同接口：
- 编码到潜空间
- 预测下一潜状态
- 潜空间维度管理

所有具体 JEPA 变体应继承本基类，实现 encode 和 predict 的差异化逻辑。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base import BaseModule


class BaseJEPAEncoder(BaseModule):
    """JEPA 编码器基类 — 统一5个变体的共同接口

    提供：
    - 潜空间维度（latent_dim）管理
    - 隐藏维度（hidden_dim）管理
    - 前向传播（forward）默认调用 encode

    子类必须实现：
    - encode(x): 将输入编码到潜空间
    - predict(z_current): 预测下一潜状态

    用法:
        class MyJEPA(BaseJEPAEncoder):
            def encode(self, x):
                ...
                return z
            def predict(self, z_current):
                ...
                return z_pred
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int = 256,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        self.input_dim = int(input_dim)
        self._latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)

    # ---- 抽象方法 ----
    def encode(self, x: "torch.Tensor") -> "torch.Tensor":
        """将输入编码到潜空间 — 子类必须实现

        Args:
            x: 输入张量

        Returns:
            潜空间表示张量

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须实现 encode(x) 方法"
        )

    def predict(self, z_current: "torch.Tensor") -> "torch.Tensor":
        """预测下一潜状态 — 子类必须实现

        Args:
            z_current: 当前潜状态张量

        Returns:
            预测的下一潜状态张量

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须实现 predict(z_current) 方法"
        )

    # ---- 信息查询 ----
    def get_latent_dim(self) -> int:
        """获取潜空间维度"""
        return self._latent_dim

    # ---- 前向传播 ----
    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """前向传播 — 默认调用 encode

        子类如需联合编码 + 预测，可覆盖本方法。

        Args:
            x: 输入张量

        Returns:
            潜空间编码
        """
        return self.encode(x)

    @property
    def latent_dim(self) -> int:
        """潜空间维度"""
        return self._latent_dim


__all__ = ["BaseJEPAEncoder"]
