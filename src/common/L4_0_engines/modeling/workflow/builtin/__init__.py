# -*- coding: utf-8 -*-
"""
内置工作流 Skill 集合

封装系统启动时即存在的基础工作流，作为 WorkflowRegistry 的默认注册项：
  - BuilderReviewerSkill: 双脑体构建+审查工作流（左脑构建→右脑审查→胼胝体闭环反馈）
  - SeedInjectionSkill: 种子权重注入工作流（封装 DynamicBrainAssembler._load_seed_layers）
  - CognitiveGradientSkill: 认知梯度计算工作流（封装 _compute_cognitive_gradient）
  - InformationFlowSkill: 信息流推理工作流（封装 run_information_flow）

设计原则: Skill 是薄封装层，不重造底层逻辑，只做依赖声明 + 处理器注册 + 委托调用。

设计文档: docs/design/脑区工作流动态扩展专项方案.md 第六章 Phase 2
"""

from common.L4_0_engines.modeling.workflow.builtin.builder_reviewer import BuilderReviewerSkill
from common.L4_0_engines.modeling.workflow.builtin.seed_injection import SeedInjectionSkill
from common.L4_0_engines.modeling.workflow.builtin.cognitive_gradient import CognitiveGradientSkill
from common.L4_0_engines.modeling.workflow.builtin.information_flow import InformationFlowSkill

# 内置 Skill 注册清单（供 DynamicBrainAssembler 启动时批量注册）
BUILTIN_SKILLS = [
    BuilderReviewerSkill,
    SeedInjectionSkill,
    CognitiveGradientSkill,
    InformationFlowSkill,
]

__all__ = [
    "BuilderReviewerSkill",
    "SeedInjectionSkill",
    "CognitiveGradientSkill",
    "InformationFlowSkill",
    "BUILTIN_SKILLS",
]
