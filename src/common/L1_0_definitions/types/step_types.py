# -*- coding: utf-8 -*-
"""
Step 上下文与结果数据类（L1 基础层）

所有模块的 step() 方法应使用 StepContext 作为输入，
StepResult 作为输出，形成标准化的接口。

各领域模块可以继承并扩展这些基础类以满足特定需求。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from enum import Enum


class StepStatus(Enum):
    """步骤执行状态"""
    SUCCESS = "success"
    FAILURE = "failure"
    SKIPPED = "skipped"
    PARTIAL = "partial"


@dataclass
class StepContext:
    """步骤执行上下文 - 统一的输入格式

    所有模块的 step() 方法都接受 StepContext，
    通过 data 字段传递领域特定数据。
    """
    step_id: str = ""
    timestamp: float = 0.0
    data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    previous_results: List["StepResult"] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value


@dataclass
class StepResult:
    """步骤执行结果 - 统一的输出格式

    所有模块的 step() 方法都返回 StepResult，
    通过 data 字段传递领域特定数据。

    各领域模块可以继承此类添加额外字段。
    """
    status: StepStatus = StepStatus.SUCCESS
    success: bool = True
    message: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    step: int = 0
    error: Optional[str] = None

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> "StepResult":
        """设置数据字段（builder 模式，支持链式调用）"""
        self.data[key] = value
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value if isinstance(self.status, StepStatus) else self.status,
            "success": self.success,
            "message": self.message,
            "data": self.data,
            "metadata": self.metadata,
            "duration_ms": round(self.duration_ms, 2),
            "step": self.step,
            "error": self.error,
        }

    @classmethod
    def ok(cls, data: Dict[str, Any] = None, message: str = "") -> "StepResult":
        return cls(
            status=StepStatus.SUCCESS,
            success=True,
            message=message,
            data=data or {},
        )

    @classmethod
    def fail(cls, error: str, message: str = "") -> "StepResult":
        return cls(
            status=StepStatus.FAILURE,
            success=False,
            message=message or error,
            error=error,
        )


__all__ = ["StepStatus", "StepContext", "StepResult"]