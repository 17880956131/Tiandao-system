#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
天道系统 - 研究整合总控模块
统一管理所有研究整合功能
"""
from common.L3_0_base import BaseModule

import logging
import time
from typing import Dict, Any, List, Optional

from common.L3_0_base.models_cognitive.princeton_analyzer import (
    PrincetonNatureAnalyzer,
)
from common.L3_0_base.models_cognitive.research.integration_engine import (
    ResearchIntegrationEngine,
)

from ._types import SystemStatus, IntegrationProject


class ResearchIntegrationOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。ResearchIntegrationOrchestrator是研究整合编排器，协调多子系统研究项目整合，管理IntegrationProject生命周期。)
    研究整合编排器"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name='ResearchIntegrationOrchestrator')
        self.config = config or {}

        # 初始化子系统
        self._init_subsystems()

        # 项目管理
        self.projects: Dict[str, IntegrationProject] = {}
        self.active_project: Optional[str] = None

        # 系统状态
        self.current_status: SystemStatus = SystemStatus.IDLE
        self.status_history: List[Dict[str, Any]] = []

        self.logger.info("研究整合编排器初始化完成")

    def _init_subsystems(self):
        """初始化子系统"""
        self.research_engine = ResearchIntegrationEngine()
        self.princeton_analyzer = PrincetonNatureAnalyzer()

    def create_integration_project(self, project_name: str, project_description: str = "",
                                   research_description: str = "", source: str = "") -> IntegrationProject:
        """
        创建整合项目

        Args:
          project_name: 项目名称
          project_description: 项目描述
          research_description: 研究描述
          source: 研究来源

        Returns:
          整合项目
        """
        self.logger.info("创建整合项目: %s", project_name)
        self._update_status(SystemStatus.ANALYZING)

        # 分析研究
        findings = self.research_engine.analyze_research(
            research_description, source)

        # 专项分析(如果来源包含普林斯顿)
        princeton_analysis = None
        if "普林斯顿" in project_name or "普林斯顿" in research_description:
            princeton_analysis = self.princeton_analyzer.analyze_from_description(
                research_description)

        # 创建项目
        project_id = f"project_{int(time.time() * 1000)}"
        project = IntegrationProject(
            project_id=project_id,
            project_name=project_name,
            project_description=project_description,
            status=SystemStatus.ANALYZING,
            research_findings=[f.finding_id for f in findings]
        )

        # 如果有普林斯顿分析,使用其路线图
        if princeton_analysis and "roadmap" in princeton_analysis:
            project.roadmap = princeton_analysis["roadmap"]
            project.target_modules = []
            for suggestion in princeton_analysis.get("integration_suggestions", []):
                project.target_modules.extend(
                    suggestion.get("target_modules", []))
            project.target_modules = list(set(project.target_modules))

        # 保存项目
        self.projects[project_id] = project
        self.active_project = project_id

        self._update_status(SystemStatus.PLANNING)

        self.logger.info("项目创建成功: %s", project_id)
        return project

    def get_project_plan(self, project_id: Optional[str] = None) -> Dict[str, Any]:
        """
        获取项目计划

        Args:
          project_id: 项目ID(默认使用活动项目)

        Returns:
          项目计划
        """
        target_id = project_id or self.active_project
        if not target_id or target_id not in self.projects:
            return {"status": "project_not_found"}

        project = self.projects[target_id]
        self._update_status(SystemStatus.PLANNING)

        # 获取第一个发现的详细计划
        detailed_plan = None
        if project.research_findings:
            detailed_plan = self.research_engine.get_integration_plan(
                project.research_findings[0]
            )

        return {
            "project_id": project.project_id,
            "project_name": project.project_name,
            "status": project.status.value,
            "progress": project.progress,
            "roadmap": project.roadmap,
            "target_modules": project.target_modules,
            "detailed_plan": detailed_plan
        }

    def start_implementation(self, project_id: Optional[str] = None) -> Dict[str, Any]:
        """
        开始实施

        Args:
          project_id: 项目ID

        Returns:
          实施状态
        """
        target_id = project_id or self.active_project
        if not target_id or target_id not in self.projects:
            return {"status": "project_not_found"}

        project = self.projects[target_id]
        self._update_status(SystemStatus.IMPLEMENTING)
        project.status = SystemStatus.IMPLEMENTING

        return {
            "status": "implementation_started",
            "project_id": target_id,
            "modules_to_update": project.target_modules,
            "next_steps": self._get_next_steps(project)
        }

    def _get_next_steps(self, project: IntegrationProject) -> List[str]:
        """获取下一步"""
        steps = []

        if not project.roadmap:
            return ["开始研究分析"]

        # 找到当前阶段
        current_phase = None
        for i, phase in enumerate(project.roadmap):
            if i * 0.25 <= project.progress < (i + 1) * 0.25:
                current_phase = phase
                break

        if current_phase:
            steps.extend(current_phase.get("tasks", []))

        return steps

    def update_project_progress(self, progress_delta: float,
                                notes: str = "",
                                project_id: Optional[str] = None) -> Dict[str, Any]:
        """
        更新项目进度

        Args:
          progress_delta: 进度增量 (0-1)
          notes: 更新说明
          project_id: 项目ID

        Returns:
          更新后的项目信息
        """
        target_id = project_id or self.active_project
        if not target_id or target_id not in self.projects:
            return {"status": "project_not_found"}

        project = self.projects[target_id]
        project.progress = min(
            1.0, max(0.0, project.progress + progress_delta))
        project.updated_at = time.time()

        # 根据进度更新状态
        if project.progress >= 1.0:
            project.status = SystemStatus.TESTING
            self._update_status(SystemStatus.TESTING)
        elif project.progress > 0.5:
            project.status = SystemStatus.IMPLEMENTING
            self._update_status(SystemStatus.IMPLEMENTING)

        return {
            "project_id": project_id,
            "new_progress": project.progress,
            "status": project.status.value,
            "notes": notes
        }

    def get_dashboard(self) -> Dict[str, Any]:
        """获取整合仪表板"""
        dashboard_data = self.research_engine.get_research_dashboard()

        # 项目统计
        project_stats = {
            "total_projects": len(self.projects),
            "active_projects": len([p for p in self.projects.values()
                                    if p.status not in (SystemStatus.IDLE, SystemStatus.TESTING)]),
            "avg_progress": 0.0
        }

        if self.projects:
            avg_progress = sum(
                p.progress for p in self.projects.values()) / len(self.projects)
            project_stats["avg_progress"] = avg_progress

        # 最新项目
        recent_projects = sorted(
            self.projects.values(),
            key=lambda p: p.created_at,
            reverse=True
        )[:5]

        return {
            "system_status": self.current_status.value,
            "research_dashboard": dashboard_data,
            "projects": project_stats,
            "recent_projects": [
                {
                    "project_id": p.project_id,
                    "name": p.project_name,
                    "status": p.status.value,
                    "progress": p.progress
                }
                for p in recent_projects
            ]
        }

    def _update_status(self, new_status: SystemStatus):
        """更新系统状态"""
        self.status_history.append({
            "from": self.current_status.value,
            "to": new_status.value,
            "timestamp": time.time()
        })
        self.current_status = new_status

    def get_orchestrator_status(self) -> Dict[str, Any]:
        """获取编排器状态"""
        return {
            "current_status": self.current_status.value,
            "active_project": self.active_project,
            "total_projects": len(self.projects),
            "subsystems_ready": True,
            "status_history_count": len(self.status_history)
        }

# 便捷函数


def integrate_research(research_description: str, source: str = "",
                       project_name: str = "研究整合项目") -> Dict[str, Any]:
    """
    一站式研究整合

    Args:
      research_description: 研究描述
      source: 研究来源
      project_name: 项目名称

    Returns:
      整合结果
    """
    orchestrator = ResearchIntegrationOrchestrator()

    # 创建项目
    project = orchestrator.create_integration_project(
        project_name=project_name,
        research_description=research_description,
        source=source
    )

    # 获取计划
    plan = orchestrator.get_project_plan()

    return {
        "project": {
            "id": project.project_id,
            "name": project.project_name
        },
        "plan": plan,
        "dashboard": orchestrator.get_dashboard()
    }
