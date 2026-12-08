# -*- coding: utf-8 -*-
"""
天工 (Tiangong) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.task_builder (arch_name: TaskBuilder)

底层代码应使用中性名:
    from systems.task_builder import TaskBuilderSystem
"""
from systems.task_builder import *  # noqa: F401,F403
from systems.task_builder import __all__  # noqa: F401

from systems.task_builder import (  # noqa: F401
    TiangongPonytailFilter,
    PonytailIntensity,
    PonytailFilterResult,
    WorkMonitor,
    WorkTask,
    Subtask,
    SubtaskStatus,
    ManusTiangongExecutor,
    TaskPlan,
    ExecutionTrace,
    TaskBuilderSystem,
    TiangongSystem,
)
