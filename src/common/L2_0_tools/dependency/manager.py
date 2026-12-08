# -*- coding: utf-8 -*-
"""依赖管理器 — 检查运行时依赖是否满足，按事件触发更新

由 runtime 层的硬件加速器等组件在初始化时调用，确认所需依赖（torch/tf/jax 等）
可用后再继续。轻量级实现：只做存在性检查，不自动安装。
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import importlib
import logging
from typing import Dict, List

logger = logging.getLogger("DependencyManager")


class L2DependencyManager(ToolBase):
    """依赖管理器（单例）"""

    _instance: "DependencyManager | None" = None

    def __init__(self) -> None:
        self._satisfied: Dict[str, bool] = {}
        self._known: List[str] = [
            "torch", "tensorflow", "jax", "numpy", "yaml", "psutil",
        ]

    def check_and_update_on_event(self, event_name: str) -> bool:
        """事件触发依赖检查。返回 True 表示所有已知依赖可用。"""
        logger.debug("dependency check on event: %s", event_name)
        all_ok = True
        for name in self._known:
            ok = self._probe(name)
            self._satisfied[name] = ok
            if not ok:
                all_ok = False
        return all_ok

    def is_satisfied(self, name: str) -> bool:
        """查询某个依赖是否满足（需先调用 check_and_update_on_event）。"""
        return self._satisfied.get(name, False)

    @staticmethod
    def _probe(name: str) -> bool:
        try:
            importlib.import_module(name)
            return True
        except Exception:
            return False


def get_dependency_manager() -> DependencyManager:
    """获取依赖管理器单例"""
    if DependencyManager._instance is None:
        DependencyManager._instance = DependencyManager()
    return DependencyManager._instance


__all__ = ["get_dependency_manager"]
