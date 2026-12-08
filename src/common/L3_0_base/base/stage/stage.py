# -*- coding: utf-8 -*-
"""
基础阶段类 - 流水线阶段的基类

所有流水线阶段都继承 BaseStage，提供统一的 run() 接口，
确保不同阶段可以无缝组合。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, List

from ..module.module import BaseModule
from common.L1_0_definitions.types.step_types import StepContext, StepResult


@dataclass
class StageOutput:
    """阶段输出数据类"""
    success: bool = True
    data: Dict[str, Any] = field(default_factory=dict)
    message: str = ""
    duration_ms: float = 0.0
    stage_name: str = ""
    confidence: 'Any' = None
    elapsed_ms: 'Any' = None
    should_continue: 'Any' = None
    stage: 'Any' = None

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value


class BaseStage(BaseModule):
    """流水线阶段基类

    用法:
        class MyStage(BaseStage):
            def _run(self, context: StepContext) -> StageOutput:
                # 具体处理逻辑
                return StageOutput.success(data={"result": ...})
    """

    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._input_schema: Dict[str, type] = {}
        self._output_schema: Dict[str, type] = {}

    def run(self, context: StepContext = None) -> StageOutput:
        """执行阶段处理

        Args:
            context: 步骤上下文，包含输入数据

        Returns:
            StageOutput 阶段输出
        """
        if context is None:
            context = StepContext()
        if not self._initialized:
            self.initialize()
        return self._run(context)

    def _run(self, context: StepContext) -> StageOutput:
        """子类重写此方法实现具体的阶段处理逻辑"""
        raise NotImplementedError("子类必须实现 _run 方法")

    def step(self, context: StepContext = None) -> StepResult:
        """统一的 step() 接口，返回 StepResult 格式"""
        output = self.run(context)
        return StepResult(
            success=output.success,
            message=output.message,
            data=output.data,
            duration_ms=output.duration_ms,
        )

    def validate_input(self, data: Dict[str, Any]) -> bool:
        """验证输入数据格式"""
        if not self._input_schema:
            return True
        for key, expected_type in self._input_schema.items():
            if key not in data:
                self.logger.warning("缺少输入字段: %s", key)
                return False
            if not isinstance(data[key], expected_type):
                self.logger.warning(
                    "输入字段类型不匹配: %s, 期望 %s, 实际 %s",
                    key, expected_type, type(data[key]))
                return False
        return True
