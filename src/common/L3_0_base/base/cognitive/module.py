# -*- coding: utf-8 -*-
"""认知模块基类 — 统一感知/记忆/推理/决策等模块级接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一 60+ 认知模块实现的共同接口
  - 与 BaseCognitiveCore 协同:
      * BaseCognitiveCore 是核心抽象, 维护 CognitiveState（核心状态机）
      * BaseCognitiveModule 是模块级抽象, 执行具体认知处理（输入→输出变换）
      * Core 管"全局认知状态", Module 管"单一认知处理流程"
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule


class BaseCognitiveModule(BaseModule):
    """认知模块基类

    所有具体认知模块（感知/记忆/推理/决策/注意力/规划等）应继承此类，
    并实现抽象方法 `process`。不同方向的差异通过 `module_type` 配置区分,
    禁止为每种认知功能创建独立基类（规则 J）。

    与 BaseCognitiveCore 的分工:
        - BaseCognitiveCore: 维护全局 CognitiveState（注意力/能量/聚焦等）
        - BaseCognitiveModule: 执行具体认知处理（输入状态→输出状态）

    用法:
        class MemoryModule(BaseCognitiveModule):
            def __init__(self):
                super().__init__(module_type="memory")

            def process(self, input_state):
                # 具体记忆处理逻辑
                return output_state
    """

    def __init__(
        self,
        module_type: str = "generic",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        if not module_type or not isinstance(module_type, str):
            raise ValueError(
                f"module_type 必须为非空字符串, 当前: {module_type}"
            )
        self.module_type = module_type
        # 模块内部状态（不同于 CognitiveCore 的全局 CognitiveState）
        self._internal_state: Dict[str, Any] = {}

    def process(self, input_state: Any) -> Any:
        """认知处理入口 — 子类必须实现

        Args:
            input_state: 输入状态（可以是张量/字典/认知状态对象）

        Returns:
            output_state: 处理后的输出状态
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 process()"
        )

    def get_cognitive_type(self) -> str:
        """返回认知模块类型标识"""
        return self.module_type

    def get_state(self) -> Dict[str, Any]:
        """返回模块内部状态快照"""
        return dict(self._internal_state)

    def reset_state(self) -> None:
        """重置模块内部状态"""
        self._internal_state.clear()

    def forward(self, input_state: Any) -> Any:
        """forward 调用 process, 兼容 nn.Module 风格调用"""
        return self.process(input_state)


__all__ = ["BaseCognitiveModule"]
