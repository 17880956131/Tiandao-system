# -*- coding: utf-8 -*-
"""
天道系统 — 训练工作流引擎
================================================
TrainingWorkflowEngine: 根据配置动态加载和执行训练流程

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from common.L3_0_base.config.config_router import load_yaml_config
from common.L4_0_engines.training.workflow.base import TrainingStep, get_step_class
from common.L3_0_base.train.context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


class TrainingWorkflowEngine:
    """训练工作流引擎

    根据配置文件定义的步骤顺序，动态执行训练流程。

    使用方法：
        engine = TrainingWorkflowEngine()
        engine.load_workflow("language_understanding")

        context = TrainingContext(text="hello", step_num=0)
        result = engine.run(context)
    """

    def __init__(self):
        self.steps: List[TrainingStep] = []
        self.workflow_name: str = ""
        self.workflow_config: Dict[str, Any] = {}

    def load_workflow(self, workflow_name: str):
        """加载训练流程配置

        Args:
            workflow_name: 流程名称（对应配置文件名）
        """
        self.workflow_name = workflow_name

        # 从配置路由加载配置
        try:
            config = load_yaml_config(f"workflow_{workflow_name}")
            self.workflow_config = config.get('workflow', {})
        except Exception as e:
            _logger.warning(
                "[WorkflowEngine] 加载流程配置失败: %s, 使用默认流程",
                workflow_name,
                e,
            )
            self.workflow_config = self._get_default_workflow()

        # 解析步骤
        self.steps = []
        for step_cfg in self.workflow_config.get('steps', []):
            step_id = step_cfg['step_id']
            step_type = step_cfg['component']

            step_class = get_step_class(step_type)
            if step_class is not None:
                step = step_class(step_id, step_cfg)
                self.steps.append(step)
            else:
                _logger.warning(
                    "[WorkflowEngine] 未找到步骤类型: %s (step_id=%s)",
                    step_type, step_id,
                )

        _logger.info(
            "[WorkflowEngine] 流程 '%s' 加载完成: %d 个步骤",
            workflow_name, len(self.steps),
        )

    def run(self, context: TrainingContext) -> TrainingContext:
        """执行完整训练流程

        Args:
            context: 初始训练上下文

        Returns:
            执行完所有步骤后的训练上下文
        """
        if not self.steps:
            _logger.warning("[WorkflowEngine] 没有可执行的步骤")
            return context

        for step in self.steps:
            context = step.execute(context)

        return context

    def get_steps_info(self) -> List[Dict[str, Any]]:
        """获取步骤信息"""
        return [
            {
                'step_id': step.step_id,
                'enabled': step.enabled,
                'params': step.params,
            }
            for step in self.steps
        ]

    def _get_default_workflow(self) -> Dict[str, Any]:
        """获取默认训练流程配置"""
        return {
            'name': 'default',
            'description': '默认训练流程',
            'steps': [
                {
                    'step_id': 'init_check',
                    'component': 'workflow.steps.init_check',
                    'enabled': True,
                },
                {
                    'step_id': 'text_preprocess',
                    'component': 'workflow.steps.text_preprocessor',
                    'enabled': True,
                },
                {
                    'step_id': 'forward_core',
                    'component': 'workflow.steps.core_forward',
                    'enabled': True,
                },
                {
                    'step_id': 'compute_loss',
                    'component': 'workflow.steps.loss_computer',
                    'enabled': True,
                },
                {
                    'step_id': 'backward',
                    'component': 'workflow.steps.backward_executor',
                    'enabled': True,
                },
            ],
        }
