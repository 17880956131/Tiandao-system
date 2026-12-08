#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""天道系统 - 研究整合快速开始 — A类接线型（演示脚本）

本文件为快速开始/演示脚本，非运行时接线。

A类降解记录：
  - 2026-07-15: 标记为演示脚本
"""

from common.L4_1_models.cognitive.research.integration.orchestrator import (
    ResearchIntegrationOrchestrator,
    integrate_research
)
import sys
import os

if __name__ == "__main__":
    print("=" * 80)
    print("天道系统 - 研究整合快速开始")
    print("=" * 80)

    print("\n[步骤1]导入核心模块")
    print("-" * 80)

    print("✓ 核心模块导入成功")

    print("\n[步骤2]初始化编排器")
    print("-" * 80)

    orchestrator = ResearchIntegrationOrchestrator()
    print("✓ 研究整合编排器初始化完成")
    print(f"  状态: {orchestrator.get_orchestrator_status()['current_status']}")

    print("\n[步骤3]创建整合项目 - 以普林斯顿Nature研究为例")
    print("-" * 80)

    research_description = """
    普林斯顿Nature:重塑AI底层逻辑
    本研究探讨了全新的人工智能架构和学习范式,旨在重新思考AI的底层工作原理.
    """

    project = orchestrator.create_integration_project(
        project_name="普林斯顿Nature研究整合",
        project_description="将普林斯顿Nature研究成果整合到天道系统",
        research_description=research_description,
        source="抖音视频 普林斯顿Nature研究"
    )

    print("✓ 项目创建成功")
    print(f"  项目ID: {project.project_id}")
    print(f"  项目名称: {project.project_name}")
    print(f"  当前状态: {project.status.value}")
    print(f"  相关发现数: {len(project.research_findings)}")

    print("\n[步骤4]获取详细整合计划")
    print("-" * 80)

    plan = orchestrator.get_project_plan()
    print("✓ 获取计划成功")
    print(f"  目标模块: {', '.join(plan['target_modules'])}")
    print(f"  路线图阶段数: {len(plan['roadmap'])}")

    if plan['roadmap']:
        print("\n路线图摘要:")
        for phase in plan['roadmap']:
            print(f"  📅 {phase['phase']} - {phase['duration']}")

    print("\n[步骤5]查看研究仪表板")
    print("-" * 80)

    dashboard = orchestrator.get_dashboard()
    print("✓ 系统总览:")
    print(f"  系统状态: {dashboard['system_status']}")
    print(f"  研究发现数: {dashboard['research_dashboard']['total_findings']}")
    print(f"  项目总数: {dashboard['projects']['total_projects']}")
    print(f"  平均进度: {dashboard['projects']['avg_progress']:.0%}")

    print("\n[步骤6]开始实施")
    print("-" * 80)

    impl_status = orchestrator.start_implementation()
    print("✓ 开始实施:")
    print(f"  状态: {impl_status['status']}")
    print(f"  目标模块数: {len(impl_status['modules_to_update'])}")
    print("\n下一步:")
    for step in impl_status['next_steps'][:3]:
        print(f"  - {step}")

    print("\n[步骤7]更新进度模拟")
    print("-" * 80)

    progress_update = orchestrator.update_project_progress(0.25, "完成研究分析阶段")
    print(f"✓ 进度更新: {progress_update['new_progress']:.0%}")
    print(f"  项目状态: {progress_update['status']}")

    progress_update = orchestrator.update_project_progress(0.25, "完成方案设计阶段")
    print(f"✓ 进度更新: {progress_update['new_progress']:.0%}")

    progress_update = orchestrator.update_project_progress(0.25, "完成核心模块更新")
    print(f"✓ 进度更新: {progress_update['new_progress']:.0%}")

    print("\n[步骤8]查看最终状态")
    print("-" * 80)

    final_status = orchestrator.get_orchestrator_status()
    final_plan = orchestrator.get_project_plan()
    print(f"✓ 系统状态: {final_status['current_status']}")
    print(f"✓ 项目进度: {final_plan['progress']:.0%}")

    print("\n[步骤9]便捷函数 - 一站式整合")
    print("-" * 80)

    quick_result = integrate_research(
        "未来研究",
        source="预印本",
        project_name="快速整合项目"
    )
    print("✓ 快速整合完成")
    print(f"  项目ID: {quick_result['project']['id']}")
    print(f"  项目名称: {quick_result['project']['name']}")

    print("\n" + "=" * 80)
    print("快速开始完成!")
    print("=" * 80)

    print("""
    🚀 使用指南

    1. 单个使用子模块:
       - 研究整合: from common.L4_1_models.cognitive.research_integration_engine import ResearchIntegrationEngine
       - 专项分析: from common.L3_0_base.models_cognitive.princeton_analyzer import PrincetonNatureAnalyzer

    2. 使用编排器(推荐):
       - 项目管理: ResearchIntegrationOrchestrator
       - 一站式: integrate_research()

    3. 核心功能:
       - 创建整合项目
       - 获取整合计划
       - 追踪项目进度
       - 查看研究仪表板

    📚 相关模块:
    - concept_graph_fusion.py - 概念图谱融合
    - mind_map_enhanced_fusion.py - 增强思维导图
    - spontaneous_world_model.py - 自发世界模型
    - intrinsic_motivation.py - 内在动机
    """)
