# -*- coding: utf-8 -*-
"""
基础训练器类 - 所有训练模块的基类

提供统一的训练循环、回调机制、指标追踪等功能。
"""
from __future__ import annotations

from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field

from ..module.module import BaseModule

# TrainingMetrics 已下沉到 L1 定义层（2026-08-01 治理）
# 原 TYPE_CHECKING 守卫已不需要，因为 L1 不反向依赖 L3
from common.L1_0_definitions.types.training.core_types import TrainingMetrics


class BaseTrainer(BaseModule):
    """训练器基类

    用法:
        class MyTrainer(BaseTrainer):
            def _train_step(self, batch) -> TrainingMetrics:
                # 单步训练逻辑
                loss = self.model(batch)
                loss.backward()
                return TrainingMetrics(loss=loss.item())
    """

    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._callbacks: Dict[str, List[Callable]] = {
            "on_epoch_start": [],
            "on_epoch_end": [],
            "on_step_start": [],
            "on_step_end": [],
            "on_train_start": [],
            "on_train_end": [],
        }
        self._history: List[TrainingMetrics] = []
        self._current_epoch = 0
        self._current_step = 0
        self._is_training = False

    def train(self, epochs: int = 1, **kwargs) -> List[TrainingMetrics]:
        """执行训练

        Args:
            epochs: 训练轮数
            **kwargs: 训练参数

        Returns:
            训练历史指标列表
        """
        if not self._initialized:
            self.initialize()

        self._is_training = True
        self._run_callbacks("on_train_start")

        try:
            for epoch in range(epochs):
                self._current_epoch = epoch
                self._run_callbacks("on_epoch_start", epoch)

                self._train_epoch(epoch, **kwargs)

                self._run_callbacks("on_epoch_end", epoch)
        finally:
            self._is_training = False
            self._run_callbacks("on_train_end")

        return self._history

    def _train_epoch(self, epoch: int, **kwargs):
        """子类重写此方法实现单 epoch 训练逻辑"""
        raise NotImplementedError("子类必须实现 _train_epoch 方法")

    def _train_step(self, batch) -> TrainingMetrics:
        """子类重写此方法实现单步训练逻辑"""
        raise NotImplementedError("子类必须实现 _train_step 方法")

    def register_callback(self, event: str, callback: Callable):
        """注册训练回调"""
        if event in self._callbacks:
            self._callbacks[event].append(callback)
        else:
            self.logger.warning("未知回调事件: %s", event)

    def _run_callbacks(self, event: str, *args, **kwargs):
        """运行指定事件的所有回调"""
        for callback in self._callbacks.get(event, []):
            try:
                callback(*args, **kwargs)
            except Exception as e:
                self.logger.warning("回调执行失败 %s: %s", event, e)

    def get_history(self) -> List[TrainingMetrics]:
        return list(self._history)

    def is_training(self) -> bool:
        return self._is_training

    def stop(self):
        """停止训练"""
        self._is_training = False
