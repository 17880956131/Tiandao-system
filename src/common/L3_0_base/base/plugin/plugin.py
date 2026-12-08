# -*- coding: utf-8 -*-
"""插件基类 — AlgorithmPlugin / PluginContext

下沉到 L3_0_foundation 以消除 L2→L5 / L2→L4 反向依赖。
L5_0_core/plugin/core.py 与 L2_0_tools/plugins/* 均从此处导入。
"""
from __future__ import annotations

import logging
from abc import ABC
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from common.L3_0_base.base.module.module import BaseModule

logger = logging.getLogger("AlgorithmPlugin")


@dataclass
class PluginContext:
    """插件运行时上下文 — 跨阶段共享的状态数据"""
    tick: int = 0
    query: str = ""
    concept: str = ""
    energy: float = 0.5
    entropy: float = 0.5
    attention: float = 0.5
    kg: Any = None
    weights: Any = None
    extras: Dict[str, Any] = field(default_factory=dict)


class AlgorithmPlugin(ABC, BaseModule):
    """算法插件基类 — 可插拔模型组件的统一接口

    子类通过重写 on_perceive / on_verify_input / on_verify_output /
    on_learn / on_post_action 钩子参与主循环。
    """

    plugin_id: str = ""
    phase: str = "learn"
    priority: int = 50
    enabled: bool = True
    requires: list = []
    conflicts_with: list = []
    max_memory_mb: int = 0
    standalone: bool = False
    input_schema: dict = {}
    output_schema: dict = {}
    compatible_core_versions: list = []

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.plugin_id:
            cls._hook_map = cls._collect_hooks()

    @classmethod
    def _collect_hooks(cls) -> Dict[str, bool]:
        hooks = {}
        for hook in ("on_perceive", "on_verify_input", "on_verify_output",
                      "on_learn", "on_post_action"):
            method = getattr(cls, hook, None)
            base = getattr(AlgorithmPlugin, hook, None)
            if method is not None and method is not base:
                hooks[hook] = True
        return hooks

    @property
    def capabilities(self) -> List[str]:
        return getattr(self, "_caps", [])

    @property
    def provides(self) -> List[str]:
        return self.capabilities

    def initialize(self, config: dict = None) -> bool:
        return True

    def execute(self, input_data: dict, context: PluginContext) -> dict:
        return {"status": "ok", "data": input_data}

    def health_check(self) -> bool:
        return True

    def validate_io(self, inputs: dict, outputs: dict) -> Tuple[bool, List[str]]:
        errors = []
        if self.input_schema:
            for key, schema in self.input_schema.items():
                if key not in inputs and schema.get("required", False):
                    errors.append("缺少必需输入: %s" % key)
        if self.output_schema:
            if "status" not in outputs and self.output_schema.get("status"):
                errors.append("输出缺少 status 字段")
        return len(errors) == 0, errors

    def on_perceive(self, perception, ctx):
        return perception

    def on_verify_input(self, report, perception, ctx):
        return report

    def on_verify_output(self, report, action, ctx):
        return report

    def on_learn(self, output_vr, cognitive, action, ctx):
        logger.debug("agent_plugin on_learn: cognitive=%s action=%s",
                     type(cognitive).__name__, type(action).__name__)

    def on_post_action(self, result, ctx):
        return result

    @classmethod
    def get_manifest(cls) -> dict:
        return {
            "plugin_id": cls.plugin_id,
            "phase": cls.phase,
            "priority": cls.priority,
            "hooks": list(cls._hook_map.keys()) if hasattr(cls, "_hook_map") else [],
            "enabled": cls.enabled,
            "requires": list(getattr(cls, "requires", [])),
            "conflicts_with": list(getattr(cls, "conflicts_with", [])),
            "max_memory_mb": getattr(cls, "max_memory_mb", 0),
            "standalone": getattr(cls, "standalone", False),
            "doc": (cls.__doc__ or "").strip().split("\n")[0] if cls.__doc__ else "",
        }

    @classmethod
    def validate(cls) -> bool:
        if not cls.plugin_id:
            return False
        if cls.phase not in ("perceive", "verify", "learn", "post_action"):
            return False
        return True


__all__ = ["PluginContext", "AlgorithmPlugin"]
