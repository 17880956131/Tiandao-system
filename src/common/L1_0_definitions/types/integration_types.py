# -*- coding: utf-8 -*-
"""模型集成流程类型定义"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from enum import Enum


class IntegrationPhase(Enum):
    """集成阶段"""
    INITIALIZATION = "initialization"
    MODEL_SELECTION = "model_selection"
    PREDICTION = "prediction"
    EXECUTION = "execution"
    FEEDBACK = "feedback"
    COMPLETION = "completion"


class ModelType(Enum):
    """模型类型"""
    COGNITIVE = "cognitive"
    NEURAL = "neural"
    SNN = "spiking_neural_network"
    TRANSFORMER = "transformer"
    MULTIMODAL = "multimodal"
    WORLD_MODEL = "world_model"
    KNOWLEDGE = "knowledge"
    HYBRID = 'HYBRID'
    NUMERICAL = 'NUMERICAL'
    PDE = 'PDE'
    PYTORCH = 'PYTORCH'


@dataclass
class IntegrationTask:
    """集成任务"""
    task_id: str
    task_type: str
    inputs: Dict[str, Any]
    expected_output: Optional[Any] = None
    priority: int = 0
    deadline: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


from common.L1_0_definitions.types.extraction_types import IntegrationResult


@dataclass
class ExecutionOutcome:
    """执行结果枚举类替代"""
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"
    TIMEOUT = "timeout"


def create_task(task_id: str, task_type: str, inputs: Dict[str, Any],
               **kwargs) -> IntegrationTask:
    """创建集成任务"""
    return IntegrationTask(task_id=task_id, task_type=task_type, inputs=inputs, **kwargs)


def create_result(task_id: str, success: bool, output: Any, model_id: str,
                 **kwargs) -> IntegrationResult:
    """创建集成结果"""
    return IntegrationResult(task_id=task_id, success=success, output=output, model_id=model_id, **kwargs)


# 域前缀别名 — 消除命名歧义
IntegrationModelType = ModelType
ModelIntegrationResult = IntegrationResult
