# -*- coding: utf-8 -*-
"""
天道系统 — 训练步骤基类
================================================
TrainingStep: 所有训练步骤的基类

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Type

from .context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


class TrainingStep:
    """训练步骤基类

    每个步骤实现一个功能：
    - 数据采集
    - 前向计算
    - 损失计算
    - 反向传播
    - 后处理

    使用方法：
        class MyStep(TrainingStep):
            def _execute(self, context: TrainingContext) -> TrainingContext:
                # 具体逻辑
                return context
    """

    def __init__(self, step_id: str, config: Dict[str, Any]):
        """初始化训练步骤

        Args:
            step_id: 步骤ID
            config: 步骤配置
        """
        self.step_id = step_id
        self.config = config
        self.enabled = config.get('enabled', True)
        self.params = config.get('params', {})

    def execute(self, context: TrainingContext) -> TrainingContext:
        """执行步骤

        Args:
            context: 训练上下文

        Returns:
            更新后的训练上下文
        """
        if not self.enabled:
            _logger.debug("[Step:%s] 已禁用，跳过", self.step_id)
            return context

        try:
            _logger.debug("[Step:%s] 开始执行", self.step_id)
            context = self._execute(context)
            _logger.debug("[Step:%s] 执行完成", self.step_id)
            return context
        except Exception as e:
            _logger.error("[Step:%s] 执行失败: %s", self.step_id, e)
            # 优雅降级：步骤失败不中断整个流程
            return context

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """子类实现具体逻辑

        Args:
            context: 训练上下文

        Returns:
            更新后的训练上下文
        """
        raise NotImplementedError

    def get_param(self, key: str, default: Any = None) -> Any:
        """获取参数"""
        return self.params.get(key, default)


# === 步骤注册表 ===
_STEP_REGISTRY: Dict[str, Type[TrainingStep]] = {}


def register_step(step_type: str):
    """步骤注册装饰器

    使用方法：
        @register_step("my_step")
        class MyStep(TrainingStep):
            ...
    """
    def decorator(cls: Type[TrainingStep]) -> Type[TrainingStep]:
        _STEP_REGISTRY[step_type] = cls
        _logger.debug("[StepRegistry] 注册步骤类型: %s -> %s", step_type, cls.__name__)
        return cls
    return decorator


def get_step_class(step_type: str) -> Type[TrainingStep]:
    """获取步骤类"""
    return _STEP_REGISTRY.get(step_type)


def get_registered_steps() -> Dict[str, Type[TrainingStep]]:
    """获取所有已注册步骤"""
    return _STEP_REGISTRY.copy()
