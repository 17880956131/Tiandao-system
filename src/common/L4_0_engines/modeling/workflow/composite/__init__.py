# -*- coding: utf-8 -*-
"""
组合 Skill 模块

将多个子 Skill 编排为一个复合 Skill，支持三种协作模式：
  - pipeline_with_feedback: 链式流水线 + 置信度反馈回溯
  - parallel_voting: 并行执行 + 投票聚合
  - hierarchical: 按角色优先级分层执行

设计文档: docs/design/脑区工作流动态扩展专项方案.md 第八章 Phase 4

与 SkillOrchestrator 的关系:
  - SkillOrchestrator (L5_2) 是 Feature 级编排（配置驱动，静态）
  - CompositeSkill (L4_0) 是 Skill 级编排（动态注册到 WorkflowRegistry）
  - 两者互补：CompositeSkill 用于脑区内部 Skill 编排，
    SkillOrchestrator 用于 Feature 级编排（对外接口层）
"""

from common.L4_0_engines.modeling.workflow.composite.base import CompositeSkill
from common.L4_0_engines.modeling.workflow.composite.loader import (
    CompositeSkillLoader,
    load_composite_from_yaml,
)

__all__ = ["CompositeSkill", "CompositeSkillLoader", "load_composite_from_yaml"]
