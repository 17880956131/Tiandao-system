# -*- coding: utf-8 -*-
"""冥想优化器类型定义 — re-export 桥接
类型已下沉到 L1_0_definitions.types.meditation.optimizer_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.meditation.optimizer_types import (
    SleepStage,
    PredictionErrorDict,
    DMNCheckDict,
    ObservationDict,
    MetaStatsDict,
    SessionStatsDict,
    CycleStatsDict,
    ExperimentResultDict,
)

PROJECT_ROOT = None

__all__ = [
    "PROJECT_ROOT",
    "SleepStage",
    "PredictionErrorDict",
    "DMNCheckDict",
    "ObservationDict",
    "MetaStatsDict",
    "SessionStatsDict",
    "CycleStatsDict",
    "ExperimentResultDict",
]