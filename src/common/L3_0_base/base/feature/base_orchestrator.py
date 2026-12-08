# -*- coding: utf-8 -*-
"""
BaseSkillOrchestrator - 技能编排器基类

定义 Skill 与 Feature 协同工作的抽象骨架，支持三种统筹模式：
  - 1 对 N：一个 Skill 注入多个 Feature
  - N 对 1：多个 Skill 注入一个 Feature
  - N 对 N：多个 Skill + 多个 Feature 协同

编排器位于 FeatureAssembler 之上，负责"哪个 Skill 用在哪个 Feature 上、
按什么顺序协作、何时切换"等调度问题。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.orchestration.skill_types import (
    OrchestrationMode,
    CollaborationType
)
from ..module.module import BaseModule


class BaseSkillOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。BaseSkillOrchestrator是技能编排器基类，提供_load_config/_build_orchestration/orchestrate模板方法，子类继承实现具体编排逻辑。)

    技能编排器基类

    子类需实现：
      - _load_config: 加载编排配置
      - _build_orchestration: 构建一次编排实例
      - orchestrate: 执行编排
    """

    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name, config)
        self._feature_assembler = None
        self._distiller = None
        self._orchestration_cache: Dict[str, Any] = {}
        self._stats: Dict[str, Any] = {
            "orchestrations_run": 0,
            "successful": 0,
            "failed": 0,
            "skills_applied": 0,
        }

    def set_feature_assembler(self, assembler: Any) -> None:
        """注入 FeatureAssembler 实例"""
        self._feature_assembler = assembler

    def set_distiller(self, distiller: Any) -> None:
        """注入 KnowledgeDistiller 实例"""
        self._distiller = distiller

    def list_orchestrations(self) -> List[str]:
        """列出所有已注册的编排名"""
        raise NotImplementedError

    def get_orchestration_info(self, name: str) -> Optional[Dict[str, Any]]:
        """获取编排配置信息"""
        raise NotImplementedError

    def build_orchestration(self, name: str) -> Any:
        """构建一次编排实例"""
        if name in self._orchestration_cache:
            return self._orchestration_cache[name]
        instance = self._build_orchestration(name)
        if instance is not None:
            self._orchestration_cache[name] = instance
        return instance

    def orchestrate(self, name: str, input_data: Any) -> Any:
        """执行编排"""
        raise NotImplementedError

    def get_stats(self) -> Dict[str, Any]:
        """获取编排统计"""
        return dict(self._stats)

    def clear_cache(self) -> None:
        """清空缓存"""
        self._orchestration_cache.clear()

    # ── 子类必须实现的内部方法 ──────────────────────
    def _load_config(self) -> None:
        raise NotImplementedError

    def _build_orchestration(self, name: str) -> Any:
        raise NotImplementedError


__all__ = [
    "OrchestrationMode",
    "CollaborationType",
    "BaseSkillOrchestrator",
]
