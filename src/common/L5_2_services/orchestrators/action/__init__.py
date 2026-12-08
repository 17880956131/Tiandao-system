# -*- coding: utf-8 -*-
"""动作编排子包 — action_planner + action_recorder。

通过 __getattr__ 懒加载，按需导入子模块。
"""
from __future__ import annotations

from typing import Any

_LAZY_MAP = {
    "ActionPlanner": ".action_planner:ActionPlanner",
    "ActionRecorder": ".recorder:ActionRecorder",
    "ActionReplayer": ".recorder:ActionReplayer",
    "ActionMacro": ".recorder:ActionMacro",
    "EventType": ".recorder:EventType",
    "TimedEvent": ".recorder:TimedEvent",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module 'common.L5_2_services.orchestrators.orchestrators.action' has no attribute {name!r}")
    module_path, _, attr_name = target.partition(":")
    import importlib
    mod = importlib.import_module(module_path, __name__)
    return getattr(mod, attr_name)


__all__ = list(_LAZY_MAP.keys())
