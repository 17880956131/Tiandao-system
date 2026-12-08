# -*- coding: utf-8 -*-
"""Gödel Agent — 自指智能体框架 (Self-Referential Agent Framework)

论文: Gödel Agent: A Self-Referential Agent Framework for Recursive Self-Improvement
      (Yin et al., arXiv:2410.04444, ACL 2025, Oct 2024)

目录结构:
  agent/            Agent 核心实现
    inspector.py    GödelSelfInspector — 自省模块
    updater.py      GödelSelfUpdater — 自我修改模块
    orchestrator.py GödelDecisionEngine + GödelAgent — 决策引擎与编排
  meta/             Meta-Policy 层
    policy.py       GodelMetaPolicy — PPO 学习的元策略
  bridge.py         GodelMetaBridge — 硬编码启发式→可学习 Meta-Policy 桥接

类型定义位于 L1 层:
  foundation.L1_0_definitions.types.godel.agent_types
  (AgentSnapshot, ModificationRecord)
"""

from __future__ import annotations

__all__ = [
    "GödelAgent", "GodelAgent",
    "GödelSelfInspector", "GodelSelfInspector",
    "GödelSelfUpdater", "GodelSelfUpdater",
    "GödelDecisionEngine", "GodelDecisionEngine",
    "AgentSnapshot", "ModificationRecord",
    "GodelMetaBridge",
    "CompletenessBoundary",
]

_LAZY_MAP = {
    "GödelAgent":           ".agent.orchestrator",
    "GödelSelfInspector":   ".agent.inspector",
    "GödelSelfUpdater":     ".agent.updater",
    "GödelDecisionEngine":  ".agent.orchestrator",
    "AgentSnapshot":        "common.L1_0_definitions.types.godel.agent_types",
    "ModificationRecord":   "common.L1_0_definitions.types.godel.agent_types",
    "GodelMetaBridge":      ".bridge",
    "CompletenessBoundary": ".boundary",
}

_ALIASES = {
    "GodelAgent": "GödelAgent",
    "GodelSelfInspector": "GödelSelfInspector",
    "GodelSelfUpdater": "GödelSelfUpdater",
    "GodelDecisionEngine": "GödelDecisionEngine",
}


def __getattr__(name: str):
    if name in _ALIASES:
        real_name = _ALIASES[name]
        val = __getattr__(real_name)
        globals()[name] = val
        return val
    if name in _LAZY_MAP:
        import importlib
        mod_name = _LAZY_MAP[name]
        if mod_name.startswith("."):
            mod = importlib.import_module(mod_name, __name__)
        else:
            mod = importlib.import_module(mod_name)
        if hasattr(mod, name):
            globals()[name] = getattr(mod, name)
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_MAP.keys()) + list(_ALIASES.keys()))
