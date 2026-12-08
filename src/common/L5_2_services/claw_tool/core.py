# -*- coding: utf-8 -*-
"""天道工具系统核心"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L3_0_base.base.tool import BaseToolRegistry
from typing import Any, Callable, Dict, List, Optional

from .types import (
    ToolSpec,
    PermissionLevel,
    PermissionCheckResult,
)


import logging
_logger = logging.getLogger(__name__)
class PermissionPipelineClawTool(BaseModule):
    """权限检查管道"""

    def __init__(self, default_level: PermissionLevel = PermissionLevel.WORKSPACE):
        self.default_level = default_level
        self._hooks: List[Callable] = []

    def add_hook(self, hook: Callable):
        self._hooks.append(hook)

    def check(self, level: PermissionLevel, context: str = "") -> PermissionCheckResult:
        if level.value <= self.default_level.value:
            return PermissionCheckResult(allowed=True)
        for hook in self._hooks:
            try:
                result = hook(level, context)
                if isinstance(result, PermissionCheckResult):
                    if not result.allowed:
                        return result
            except Exception as e:
                _logger.debug("check 操作失败: %s", e)
        return PermissionCheckResult(
            allowed=False,
            reason=f"权限不足: 需要 {level.name}, 当前 {self.default_level.name}",
            requires_approval=True,
        )


class L5ClawToolRegistry(BaseToolRegistry):
    """工具注册表"""

    def __init__(self):
        super().__init__(name="ClawToolRegistry")
        self._tools: Dict[str, ToolSpec] = {}
        self._categories: Dict[str, List[str]] = {}
        self._permission = PermissionPipelineClawTool()

    def register(self, spec: ToolSpec):
        self._tools[spec.name] = spec
        if spec.category not in self._categories:
            self._categories[spec.category] = []
        self._categories[spec.category].append(spec.name)

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def execute(self, name: str, params: dict = None, context: dict = None) -> dict:
        spec = self._tools.get(name)
        if not spec:
            return {"ok": False, "error": f"工具不存在: {name}"}
        if not spec.enabled:
            return {"ok": False, "error": f"工具已禁用: {name}"}
        if not spec.handler:
            return {"ok": False, "error": f"工具无处理函数: {name}"}

        check = self._permission.check(spec.permission, f"tool={name}")
        if not check.allowed:
            return {"ok": False, "error": check.reason, "requires_approval": True}

        try:
            params = params or {}
            result = spec.handler(**params)
            return {"ok": True, "result": result}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    @property
    def stats(self) -> dict:
        return {
            "registered": len(self._tools),
            "categories": len(self._categories),
        }

    def list_tools(self, category: str = None) -> List[str]:
        if category:
            return self._categories.get(category, [])
        return list(self._tools.keys())


# [修复 2026-08-17 代码内部死引用专项] 兼容别名：实际类名为 PermissionPipelineClawTool / L5ClawToolRegistry
PermissionPipeline = PermissionPipelineClawTool
ToolRegistry = L5ClawToolRegistry
