# -*- coding: utf-8 -*-
"""
学习型 Skill 模块

训练达阈值后自动产出的 Skill，区别于内置 Skill：
  - LearnedWorkflowSkill: 学习型 Skill 基类，包装 DistilledSkill 软标签为处理器
  - SkillFactory: 能力阈值检测 + Skill 产出工厂
  - persistence: 学习型 Skill 的磁盘持久化

设计文档: docs/design/脑区工作流动态扩展专项方案.md 第七章 Phase 3

硬约束合规:
  - 不重造：桥接 KnowledgeDistiller（技能蒸馏）和 ConceptMaturationTracker（成熟度检测）
  - DistilledSkill 是纯数据载体（_validate_no_executable），LearnedWorkflowSkill 包装它为可执行
  - 训练产出的是数据型 Skill（软标签/参数），不是可执行代码
"""

from common.L4_0_engines.modeling.workflow.learned.base import LearnedWorkflowSkill
from common.L4_0_engines.modeling.workflow.learned.factory import SkillFactory

__all__ = ["LearnedWorkflowSkill", "SkillFactory"]
