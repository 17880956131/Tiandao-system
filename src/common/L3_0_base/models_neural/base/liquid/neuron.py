# -*- coding: utf-8 -*-
"""
液态（Liquid）神经元基类

统一6个Liquid神经元变体的共同接口：
- 连续时间动力学（时间常数 tau）
- ODE 求解器类型查询
- 隐藏状态管理

所有具体 Liquid 神经元变体应继承本基类，只实现 forward 中的差异化求解逻辑。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base import BaseModule


class BaseLiquidNeuron(BaseModule):
    """Liquid 神经元基类 — 统一6个变体的共同接口

    提供：
    - 时间常数（time_constant）管理
    - 隐藏维度（hidden_dim）查询
    - ODE 求解器类型（ode_solver）查询
    - 隐藏状态重置

    子类必须实现：
    - forward(x): 求解 ODE 并返回输出

    用法:
        class MyLiquid(BaseLiquidNeuron):
            def forward(self, x):
                # 差异化实现：欧拉法 / 龙格库塔 / 指数积分等
                ...
                return output
    """

    # 默认 ODE 求解器类型，子类可通过类属性或方法覆盖来指定
    _ode_solver: str = "euler"

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        time_constant: float = 10.0,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self._time_constant = float(time_constant)
        # 隐藏状态延迟到首次 forward 时初始化（避免硬依赖 torch）
        self._hidden_state: Optional["torch.Tensor"] = None

    # ---- 抽象方法 ----
    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """求解 ODE 并返回输出 — 子类必须实现

        Args:
            x: 输入张量

        Returns:
            输出张量

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须实现 forward(x) 方法"
        )

    # ---- 时间常数管理 ----
    def get_time_constant(self) -> float:
        """获取当前时间常数 tau"""
        return self._time_constant

    def set_time_constant(self, tau: float) -> None:
        """设置时间常数 tau

        Args:
            tau: 新的时间常数，必须为正数

        Raises:
            ValueError: tau 非正时抛出
        """
        if tau <= 0:
            raise ValueError(f"时间常数必须为正数，收到: {tau}")
        self._time_constant = float(tau)

    def get_ode_solver(self) -> str:
        """返回 ODE 求解器类型

        返回值如 "euler" / "runge_kutta" / "exponential" 等，
        子类可通过覆盖 _ode_solver 类属性或本方法来指定。
        """
        return self._ode_solver

    # ---- 状态管理 ----
    def reset(self) -> None:
        """重置隐藏状态

        覆盖 BaseModule.reset，仅重置 Liquid 神经元的隐藏状态，
        不重置模块统计信息。
        """
        self._hidden_state = None

    @property
    def time_constant(self) -> float:
        """当前时间常数"""
        return self._time_constant


__all__ = ["BaseLiquidNeuron"]
