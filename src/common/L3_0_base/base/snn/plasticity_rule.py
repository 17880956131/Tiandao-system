# -*- coding: utf-8 -*-
"""
突触可塑性规则基类

统一5个STDP变体的共同接口：
- 学习率管理
- 脉冲时间依赖可塑性（STDP）参数（tau_plus / tau_minus）
- 权重更新接口

所有具体可塑性规则变体应继承本基类，只实现 update 中的差异化学习规则。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base import BaseModule


class BasePlasticityRule(BaseModule):
    """突触可塑性规则基类 — 统一5个变体的共同接口

    提供：
    - 学习率（learning_rate）管理
    - STDP 时间常数（tau_plus / tau_minus）
    - 规则类型（rule_type）查询

    子类必须实现：
    - update(pre_spikes, post_spikes, weights): 根据规则更新权重

    用法:
        class MySTDP(BasePlasticityRule):
            def update(self, pre_spikes, post_spikes, weights):
                # 差异化实现：经典STDP / 反向STDP / Hebbian 等
                ...
                return new_weights
    """

    # 规则类型，子类应覆盖为具体值如 "stdp" / "hebbian" / "anti_stdp"
    _rule_type: str = "base"

    def __init__(
        self,
        learning_rate: float = 0.01,
        tau_plus: float = 20.0,
        tau_minus: float = 20.0,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        self._learning_rate = float(learning_rate)
        self.tau_plus = float(tau_plus)
        self.tau_minus = float(tau_minus)

    # ---- 抽象方法 ----
    def update(
        self,
        pre_spikes: "torch.Tensor",
        post_spikes: "torch.Tensor",
        weights: "torch.Tensor",
    ) -> "torch.Tensor":
        """根据可塑性规则更新权重 — 子类必须实现

        Args:
            pre_spikes: 突触前脉冲张量
            post_spikes: 突触后脉冲张量
            weights: 当前权重张量

        Returns:
            更新后的权重张量

        Raises:
            NotImplementedError: 子类未实现时抛出
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须实现 update() 方法"
        )

    # ---- 规则信息 ----
    def get_rule_type(self) -> str:
        """返回规则类型（如 "stdp" / "hebbian" / "anti_stdp"）"""
        return self._rule_type

    # ---- 学习率管理 ----
    def get_learning_rate(self) -> float:
        """获取当前学习率"""
        return self._learning_rate

    def set_learning_rate(self, lr: float) -> None:
        """设置学习率

        Args:
            lr: 新的学习率，必须为非负数

        Raises:
            ValueError: lr 为负时抛出
        """
        if lr < 0:
            raise ValueError(f"学习率必须为非负数，收到: {lr}")
        self._learning_rate = float(lr)

    @property
    def learning_rate(self) -> float:
        """当前学习率"""
        return self._learning_rate


__all__ = ["BasePlasticityRule"]
