# -*- coding: utf-8 -*-
"""训练相关类型定义 — re-export 桥接
纯类型已下沉到 L1_0_definitions.types.training.core_types。
ToolBase 子类保留 L2。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.training.core_types import (
    TrainingConfig,
    TrainingMetrics,
    EpochResult,
    HistoricalEvent,
    EventRelationship,
    HistoricalPeriod,
    SpatialTemporalFactCoordinate,
    SpatialTemporalFactIndex,
    Fact,
    CognitiveStateSnapshot,
    AxisConfig,
)
from common.L1_0_definitions.types.meta.cognition_types import (
    SelfEvaluation,
)
from common.L2_0_tools.tools_core.tool_base import ToolBase

class EventRelationshipType(ToolBase):
    CAUSAL = "causal"
    TEMPORAL = "temporal"
    SEMANTIC = "semantic"

class CalendarSystem(ToolBase):
    WESTERN = "western"
    CHINESE = "chinese"
    CHINESE_LUNAR = "chinese_lunar"

__all__ = [
    "TrainingConfig", "TrainingMetrics", "EpochResult",
    "HistoricalEvent", "EventRelationship", "HistoricalPeriod",
    "SpatialTemporalFactCoordinate", "SpatialTemporalFactIndex", "Fact",
    "CognitiveStateSnapshot", "AxisConfig",
    "SelfEvaluation",
    "EventRelationshipType", "CalendarSystem",
]