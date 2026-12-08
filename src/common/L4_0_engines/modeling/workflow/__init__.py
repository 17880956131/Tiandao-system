# -*- coding: utf-8 -*-
"""
脑区工作流动态扩展层 (L4_0_engines.modeling.workflow)

本目录实现"工作流即 Skill"的动态注册/激活/卸载机制：
  - WorkflowSkill: 工作流技能基类，所有脑区工作流的统一接口
  - WorkflowRegistry: 工作流技能注册表，动态管理所有 Skill

设计文档: docs/design/脑区工作流动态扩展专项方案.md
"""

from common.L4_0_engines.modeling.workflow.skill_base import WorkflowSkill
from common.L4_0_engines.modeling.workflow.registry import WorkflowRegistry

__all__ = ["WorkflowSkill", "WorkflowRegistry"]
