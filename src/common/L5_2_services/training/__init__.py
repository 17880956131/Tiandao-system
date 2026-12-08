# -*- coding: utf-8 -*-
"""训练优化子包 — 课程学习 + 知识蒸馏 + 采样 + 运行器 + 编排 + 录制

子模块:
  sampling/
    multipack_sampler.py    分布式批采样（LPT 装箱算法）
  optimization/
    curriculum.py           课程学习（难度自适应）
    distiller.py            知识蒸馏（教师→学生）
  utils/
    action_recorder.py      动作录制回放
    harness_runner.py       运行器（ObservabilityStack + HarnessRuntime）
  worldview_constructor.py  世界观构建编排（课程 + 好奇心采样）
"""

from .worldview_constructor import (
    WorldviewConstructionOrchestrator,
    CuriositySampler,
    CurriculumStage,
    WorldviewMilestone,
)

_LAZY_MAP = {
    "MultipackDistributedBatchSampler": ".sampling.multipack_sampler",
    "CurriculumScheduler": ".optimization.curriculum",
    "KnowledgeDistiller": ".optimization.distiller",
    "ActionRecorder": ".utils.action_recorder",
    "ActionReplayer": ".utils.action_recorder",
    "ActionMacro": ".utils.action_recorder",
    "TimedEvent": ".utils.action_recorder",
    "EventType": ".utils.action_recorder",
    "save_macro": ".utils.action_recorder",
    "load_macro": ".utils.action_recorder",
    "list_macros": ".utils.action_recorder",
    "delete_macro": ".utils.action_recorder",
    "make_default_callbacks": ".utils.action_recorder",
    "ObservabilityStack": ".utils.harness_runner",
    "HarnessRuntime": ".utils.harness_runner",
}


def __getattr__(name: str):
    if name in _LAZY_MAP:
        import importlib
        mod = importlib.import_module(_LAZY_MAP[name], __name__)
        if hasattr(mod, name):
            globals()[name] = getattr(mod, name)
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "WorldviewConstructionOrchestrator",
    "CuriositySampler",
    "CurriculumStage",
    "WorldviewMilestone",
    "MultipackDistributedBatchSampler",
    "CurriculumScheduler",
    "KnowledgeDistiller",
    "ActionRecorder",
    "ActionReplayer",
    "ActionMacro",
    "TimedEvent",
    "EventType",
    "save_macro",
    "load_macro",
    "list_macros",
    "delete_macro",
    "make_default_callbacks",
    "ObservabilityStack",
    "HarnessRuntime",
]