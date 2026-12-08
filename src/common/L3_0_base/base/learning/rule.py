# -*- coding: utf-8 -*-
"""学习规则基类 — 统一监督/强化/自监督/无监督等学习规则接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一学习规则实现的共同接口
  - 与 BaseTrainer 协同:
      * BaseTrainer: 管理训练循环
      * BaseLearningRule: 定义学习策略（损失函数/更新规则）
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule


class BaseLearningRule(BaseModule):
    """学习规则基类

    所有具体学习规则（监督学习/强化学习/自监督学习/无监督学习等）应继承此类，
    并实现抽象方法 `compute_loss`。不同方向的差异通过 `learning_type` 配置区分，
    禁止为每种学习类型创建独立基类（规则 J）。

    与 BaseTrainer 的分工:
        - BaseTrainer: 管理训练循环（epoch/batch/早停）
        - BaseLearningRule: 定义学习策略（损失计算/梯度更新规则）

    用法:
        class SupervisedLearning(BaseLearningRule):
            def __init__(self):
                super().__init__(learning_type="supervised")

            def compute_loss(self, predictions, targets):
                # 具体损失计算
                return loss
    """

    def __init__(
        self,
        learning_type: str = "generic",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        if not learning_type or not isinstance(learning_type, str):
            raise ValueError(
                f"learning_type 必须为非空字符串, 当前: {learning_type}"
            )
        self.learning_type = learning_type
        # 学习指标
        self._metrics: Dict[str, Any] = {}

    def compute_loss(self, predictions: Any, targets: Any) -> "torch.Tensor":
        """计算损失 — 子类必须实现

        Args:
            predictions: 模型预测输出
            targets: 目标标签

        Returns:
            损失值张量
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 compute_loss()"
        )

    def update(self, model: Any, loss: "torch.Tensor", optimizer: Any) -> None:
        """更新模型参数

        Args:
            model: 待更新模型
            loss: 损失值
            optimizer: 优化器

        Note:
            默认实现反向传播 + 优化器更新，子类可重载以实现自定义更新逻辑
        """
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def get_learning_type(self) -> str:
        """返回学习类型标识"""
        return self.learning_type

    def get_metrics(self) -> Dict[str, Any]:
        """返回学习指标快照"""
        return dict(self._metrics)

    def forward(self, predictions: Any, targets: Any) -> "torch.Tensor":
        """forward 调用 compute_loss, 兼容 nn.Module 风格调用"""
        return self.compute_loss(predictions, targets)


__all__ = ["BaseLearningRule"]