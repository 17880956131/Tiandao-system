# -*- coding: utf-8 -*-
"""
TaskBuilder (任务构建) — 执行/建造/任务监视 业务系统

与 WholeBrainSystem (全脑系统) 同级的 C4 独立业务系统（L6 业务层）。
负责任务执行、代码建造、工作监视、精简优化等能力。

[架构-品牌分离] 本目录是规范入口（arch_name: TaskBuilder）。
品牌层 systems.tiangong 仅作向后兼容再导出薄壳。
"""
from common.L3_0_base import BaseBusinessSystem

from systems.task_builder.manus_executor import (
    ManusTiangongExecutor,
    TaskPlan,
    ExecutionTrace,
)
from systems.task_builder.ponytail_filter import (
    TiangongPonytailFilter,
    PonytailIntensity,
    PonytailFilterResult,
)
from systems.task_builder.work_monitor import (
    WorkMonitor,
    WorkTask,
    Subtask,
    SubtaskStatus,
)


class TaskBuilderSystem(BaseBusinessSystem):
    """任务构建系统 — 执行建造统一编排器"""

    def __init__(self, config=None):
        super().__init__(name="tiangong_system", config=config)

    def _init_components(self) -> None:
        self.work_monitor = WorkMonitor()
        self.ponytail = TiangongPonytailFilter()
        self.executor = ManusTiangongExecutor()
        self.register_component("work_monitor", self.work_monitor)
        self.register_component("ponytail", self.ponytail)
        self.register_component("executor", self.executor)

    def _bind_components(self) -> None:
        pass

    def execute_task(self, task_name: str, steps: list,
                     priority: str = "normal"):
        """一站式任务执行入口"""
        task_id = self.work_monitor.assign_task(
            task_name, steps, priority=priority)
        self.work_monitor.start_task(task_id)
        return task_id

    def simplify_code(self, code: str, intensity=None):
        """代码精简一站式入口"""
        return self.ponytail.filter_code(code, intensity=intensity)


# 向后兼容别名（品牌名 → 中性名）
TiangongSystem = TaskBuilderSystem


__all__ = [
    "TiangongPonytailFilter",
    "PonytailIntensity",
    "PonytailFilterResult",
    "WorkMonitor",
    "WorkTask",
    "Subtask",
    "SubtaskStatus",
    "ManusTiangongExecutor",
    "TaskPlan",
    "ExecutionTrace",
    "TaskBuilderSystem",
    "TiangongSystem",
]
