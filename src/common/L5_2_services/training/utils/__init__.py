# -*- coding: utf-8 -*-
"""训练工具子包 — 动作录制回放（来自 orchestrators/action）

整改记录:
  - 2026-07-09: action_recorder 去重，正本在 orchestrators/action/recorder.py
  - 2026-07-12: harness_runner 薄壳已删除（零引用）
"""
from common.L5_2_services.orchestrators.action.recorder import (
    ActionRecorder, ActionReplayer, ActionMacro, TimedEvent,
    EventType, save_macro, load_macro, list_macros, delete_macro,
    make_default_callbacks,
)

__all__ = [
    "ActionRecorder", "ActionReplayer", "ActionMacro", "TimedEvent",
    "EventType", "save_macro", "load_macro", "list_macros", "delete_macro",
    "make_default_callbacks",
]
