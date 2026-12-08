# -*- coding: utf-8 -*-
"""优化器基类 — 统一训练/进化/超参/结构等优化器接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一 10+ 优化器实现的共同接口
  - 区别于 torch.optim.Optimizer: 本基类面向"模型级优化"（含结构/超参/训练策略）
  - 与 BaseTrainer 协同:
      * BaseTrainer 管训练循环（epoch/batch/early-stop）
      * BaseOptimizer 管优化策略（如何更新模型）
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule


class BaseOptimizer(BaseModule):
    """优化器基类

    所有具体优化器（梯度下降/进化算法/超参搜索/结构优化等）应继承此类,
    并实现抽象方法 `optimize`。不同方向的差异通过 `optimizer_type` 配置区分,
    禁止为每种优化策略创建独立基类（规则 J）。

    与 BaseTrainer 的分工:
        - BaseTrainer: 管理训练循环（epoch/batch/early-stop）
        - BaseOptimizer: 提供优化策略（如何更新模型）

    用法:
        class GradientOptimizer(BaseOptimizer):
            def __init__(self):
                super().__init__(optimizer_type="gradient")

            def optimize(self, model, data=None):
                # 具体优化逻辑
                self._metrics["loss"] = ...
                return optimized_model
    """

    def __init__(
        self,
        optimizer_type: str = "generic",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        if not optimizer_type or not isinstance(optimizer_type, str):
            raise ValueError(
                f"optimizer_type 必须为非空字符串, 当前: {optimizer_type}"
            )
        self.optimizer_type = optimizer_type
        # 优化过程指标（loss/accuracy/iterations 等）
        self._metrics: Dict[str, Any] = {}

    def optimize(self, model: Any, data: Any = None) -> Any:
        """优化入口 — 子类必须实现

        Args:
            model: 待优化模型（nn.Module / 配置对象 / 结构描述）
            data:  可选训练数据, None 表示无数据驱动优化（如结构搜索）

        Returns:
            优化后的模型（原地修改或返回新对象均可, 子类应明确）

        Note:
            子类应在 optimize 内部把指标写入 self._metrics,
            以便 get_metrics() 能返回正确结果。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 optimize()"
        )

    def get_optimization_type(self) -> str:
        """返回优化器类型标识"""
        return self.optimizer_type

    def get_metrics(self) -> Dict[str, Any]:
        """返回最近一次优化的指标快照"""
        return dict(self._metrics)

    def forward(self, model: Any, data: Any = None) -> Any:
        """forward 调用 optimize, 兼容 nn.Module 风格调用"""
        return self.optimize(model, data)


__all__ = ["BaseOptimizer"]
