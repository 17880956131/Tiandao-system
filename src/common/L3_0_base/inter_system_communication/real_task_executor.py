# -*- coding: utf-8 -*-
"""
真实任务执行器

P144: 使用真实训练适配器替换模拟训练的任务执行器。

继承自TaskExecutor，重写训练任务处理器，使用RealTrainingAdapter。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from .task_executor import TaskExecutor, TaskExecutionContext
from .negotiation import TaskRequest, NegotiationResult

_logger = logging.getLogger(__name__)


class RealTaskExecutor(TaskExecutor):
    """真实任务执行器

    使用真实训练适配器执行训练任务，其他任务类型保持模拟。
    """

    def __init__(self, training_config: Optional[Dict[str, Any]] = None):
        super().__init__()
        self._training_config = training_config or {}
        self._training_adapter = None

        # 重写训练处理器
        self._handlers["training"] = self._handle_real_training

    def _get_training_adapter(self):
        """获取或创建训练适配器（懒加载）"""
        if self._training_adapter is None:
            try:
                from common.L4_0_engines.training.real_training_adapter import RealTrainingAdapter
                self._training_adapter = RealTrainingAdapter(self._training_config)
                _logger.info(
                    "[P144] 训练适配器初始化: type=%s, available=%s",
                    self._training_adapter.get_engine_type(),
                    self._training_adapter.is_engine_available(),
                )
            except Exception as e:
                _logger.warning("[P144] 训练适配器创建失败: %s", e)
                self._training_adapter = None
        return self._training_adapter

    def _handle_real_training(self, ctx: TaskExecutionContext,
                              task: TaskRequest) -> Dict[str, Any]:
        """处理真实训练任务"""
        _logger.info("[P144] 执行真实训练任务: %s", ctx.task_id)

        adapter = self._get_training_adapter()
        if adapter is None:
            # 回退到父类的模拟训练
            _logger.warning("[P144] 训练适配器不可用，使用模拟训练")
            return self._handle_training(ctx, task)

        # 从任务payload获取训练参数
        payload = task.payload or {}
        steps = payload.get("steps", 100)
        text = payload.get("text", "天道系统全脑模型训练")

        # 进度回调
        def progress_callback(progress: float, loss: float):
            ctx.progress = progress

        # 执行训练
        result = adapter.train_steps(
            steps=steps,
            text=text,
            progress_callback=progress_callback,
        )

        # 添加任务元信息
        result["task_id"] = ctx.task_id
        result["task_type"] = "training"
        result["engine_type"] = adapter.get_engine_type()
        result["engine_available"] = adapter.is_engine_available()

        return result

    def get_training_stats(self) -> Dict[str, Any]:
        """获取训练统计"""
        adapter = self._get_training_adapter()
        if adapter:
            return adapter.get_training_stats()
        return {}
