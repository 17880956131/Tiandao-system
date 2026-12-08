# -*- coding: utf-8 -*-
"""执行器基类 — 统一工具调用/动作执行/任务调度等执行器接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一 5+ 执行器实现的共同接口
  - 与 BaseCognitiveModule 协同:
      * BaseCognitiveModule 做决策（该做什么）
      * BaseExecutor 执行决策（怎么执行）
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule


class BaseExecutor(BaseModule):
    """执行器基类

    所有具体执行器（工具调用/动作执行/任务调度/外部接口等）应继承此类，
    并实现抽象方法 `execute`。不同方向的差异通过 `executor_type` 配置区分，
    禁止为每种执行类型创建独立基类（规则 J）。

    与 BaseCognitiveModule 的分工:
        - BaseCognitiveModule: 决策层（分析输入→生成执行计划）
        - BaseExecutor: 执行层（执行计划→产生结果）

    用法:
        class ToolExecutor(BaseExecutor):
            def __init__(self):
                super().__init__(executor_type="tool")

            def execute(self, action, params=None):
                # 具体执行逻辑
                return result
    """

    def __init__(
        self,
        executor_type: str = "generic",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        if not executor_type or not isinstance(executor_type, str):
            raise ValueError(
                f"executor_type 必须为非空字符串, 当前: {executor_type}"
            )
        self.executor_type = executor_type
        # 执行状态
        self._is_running = False
        # 执行结果缓存
        self._last_result: Optional[Any] = None
        # 执行指标
        self._metrics: Dict[str, Any] = {}

    def execute(self, action: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """执行入口 — 子类必须实现

        Args:
            action: 动作类型标识（如 "tool_call", "move", "api_request"）
            params: 动作参数字典

        Returns:
            执行结果（工具返回值/动作状态/API响应等）

        Note:
            子类应在 execute 内部更新 self._is_running 和 self._last_result,
            以便 is_running() 和 get_last_result() 能返回正确结果。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 execute()"
        )

    def get_executor_type(self) -> str:
        """返回执行器类型标识"""
        return self.executor_type

    def is_running(self) -> bool:
        """返回当前是否正在执行"""
        return self._is_running

    def get_last_result(self) -> Optional[Any]:
        """返回上一次执行的结果"""
        return self._last_result

    def get_metrics(self) -> Dict[str, Any]:
        """返回最近一次执行的指标快照"""
        return dict(self._metrics)

    def forward(self, action: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """forward 调用 execute, 兼容 nn.Module 风格调用"""
        return self.execute(action, params)


__all__ = ["BaseExecutor"]