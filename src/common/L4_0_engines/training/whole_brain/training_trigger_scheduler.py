# -*- coding: utf-8 -*-
"""
[P328 2026-09-17] 训练触发阈值调度器
功能：智能判断什么时候该训练，什么时候只推理，省算力
核心原则：平时只推理积累经验，达到阈值才批量训练，防止碎片化对话直接改参数

这是第一个完全配置驱动的组件样板：
- 不硬编码在引擎里
- 通过配置文件注册
- 引擎通过智能路由调用
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch


logger = logging.getLogger(__name__)


class TrainingTriggerScheduler:
    """[P328] 训练触发阈值调度器（配置驱动组件样板）

    职责：
    1. 判断当前步要不要训练
    2. 管理反馈缓冲区
    3. 根据硬件负载动态调节训练间隔

    组件声明（P340 §十.1 配置式声明，禁止源码 @component）：
        见 configs/model/module_registry/auto_generated_components.yaml
        见 configs/services/training/training_schedulers.yaml

    用法：
        # 经组件注册表实例化（配置驱动）
        from common.L4_0_engines.infra.component_set.component_registry import (
            ComponentRegistry,
        )
        scheduler = ComponentRegistry.get_instance().get_component_instance(
            "training_trigger_scheduler"
        )

        # 每步判断
        should_train, reason = scheduler.should_train(
            step=global_step,
            feedback=user_feedback,
        )
    """

    def __init__(
        self,
        enabled: bool = True,
        train_interval_base: int = 8,
        cooldown_after_train: int = 10,
        feedback_threshold: int = 10,
        hardware_aware_interval: bool = True,
        gpu_high_load_threshold: float = 0.85,
        gpu_low_load_threshold: float = 0.30,
    ):
        """初始化训练触发调度器

        Args:
            enabled: 是否启用智能触发
            train_interval_base: 基础训练间隔（步）
            cooldown_after_train: 训练后冷却步数（防止死循环）
            feedback_threshold: 积累多少条反馈才触发
            hardware_aware_interval: 是否根据硬件负载动态调节间隔
            gpu_high_load_threshold: GPU使用率>85% → 加大间隔
            gpu_low_load_threshold: GPU使用率<30% → 减小间隔
        """
        self.enabled = enabled
        self.train_interval_base = train_interval_base
        self.train_interval_current = train_interval_base
        self.cooldown_after_train = cooldown_after_train
        self.feedback_threshold = feedback_threshold
        self.hardware_aware_interval = hardware_aware_interval
        self.gpu_high_load_threshold = gpu_high_load_threshold
        self.gpu_low_load_threshold = gpu_low_load_threshold

        # 运行时状态
        self._last_train_step: int = 0
        self._feedback_buffer: List[Dict[str, Any]] = []
        self._trigger_count: int = 0

    @classmethod
    def from_config(cls, scheduler_name: str = "training_trigger_scheduler") -> "TrainingTriggerScheduler":
        """[P595-05] 配置驱动构造（P363）：从 config_router 路由 load_yaml_config('training_schedulers')
        读 components.<name>.kwargs，调度参数不再走构造默认值。

        配置源：configs/services/training/unified/training_schedulers.yaml（已注册 services 路由表）。
        加载失败 L8 降级为默认构造（零回归）。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            comps = (load_yaml_config("training_schedulers") or {}).get("components", {}) or {}
            kwargs = (comps.get(scheduler_name, {}) or {}).get("kwargs", {}) or {}
            return cls(**kwargs)
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("[P595] TrainingTriggerScheduler.from_config 降级默认: %s", str(_e)[:80])
            return cls()

    def get_component_name(self) -> str:
        """组件名称"""
        return "training_trigger_scheduler"

    def should_train(self, step: int, feedback: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        """[P328] 智能训练触发判断

        Args:
            step: 当前全局步数
            feedback: 本次推理的反馈（可选）
                {
                    "user_says_correct": bool,  # 用户说对了吗
                    "system_confidence": float,  # 系统自信度0-1
                    "error_detected": bool,  # 检测到错误了吗
                }

        Returns:
            (是否训练, 原因说明)
        """
        if not self.enabled:
            return True, "触发机制关闭"

        steps_since_last_train = step - self._last_train_step

        # 1. 冷却期检查：刚训练完，不马上再训练
        if steps_since_last_train < self.cooldown_after_train:
            return False, f"冷却期内（{steps_since_last_train}/{self.cooldown_after_train}）"

        # 2. 反馈缓冲区记录
        if feedback is not None:
            self._feedback_buffer.append(feedback)
            # 缓冲区满了就清一半
            if len(self._feedback_buffer) > self.feedback_threshold * 2:
                self._feedback_buffer = self._feedback_buffer[-self.feedback_threshold:]

        # 3. 硬件感知动态调节间隔
        if self.hardware_aware_interval:
            self._adjust_interval_by_hardware()

        # 4. 基础间隔判断：到了间隔步数就训练
        if steps_since_last_train >= self.train_interval_current:
            # 5. 反馈样本量检查：积累足够反馈才训练
            if len(self._feedback_buffer) >= self.feedback_threshold:
                # 计算错误率
                error_count = sum(1 for f in self._feedback_buffer if f.get("error_detected", False))
                error_rate = error_count / len(self._feedback_buffer)

                # 错误率高 → 必须训练
                if error_rate > 0.3:
                    self._feedback_buffer.clear()
                    self._last_train_step = step
                    self._trigger_count += 1
                    return True, f"错误率高（{error_rate:.1%}），触发批量训练"

                # 错误率不高，但到了间隔 → 也训练（定期巩固）
                self._feedback_buffer.clear()
                self._last_train_step = step
                self._trigger_count += 1
                return True, f"到了训练间隔（{steps_since_last_train}步），定期巩固"
            else:
                # 样本不够，继续积累
                return False, f"反馈样本不够（{len(self._feedback_buffer)}/{self.feedback_threshold}）"
        else:
            return False, f"还没到间隔（{steps_since_last_train}/{self.train_interval_current}）"

    def _adjust_interval_by_hardware(self):
        """根据硬件负载动态调节训练间隔
        GPU负载高 → 加大间隔（少训练，省资源）
        GPU负载低 → 减小间隔（多训练，充分利用）
        """
        try:
            gpu_util = 0.5
            if torch.cuda.is_available():
                gpu_util = torch.cuda.utilization() / 100.0
            elif hasattr(torch, 'xpu') and torch.xpu.is_available():
                # Intel Arc GPU - 默认中等负载
                gpu_util = 0.5

            # 负载高 → 间隔翻倍
            if gpu_util > self.gpu_high_load_threshold:
                self.train_interval_current = min(self.train_interval_base * 2, 64)
            # 负载低 → 间隔减半
            elif gpu_util < self.gpu_low_load_threshold:
                self.train_interval_current = max(self.train_interval_base // 2, 2)
            # 中等负载 → 用基础间隔
            else:
                self.train_interval_current = self.train_interval_base
        except Exception as e:
            logger.warning("_adjust_interval_by_hardware 执行失败: %s", e)
            # 探测失败，用默认间隔
            self.train_interval_current = self.train_interval_base

    def get_stats(self) -> Dict[str, Any]:
        """获取调度器统计信息"""
        return {
            "component": self.get_component_name(),
            "enabled": self.enabled,
            "current_interval": self.train_interval_current,
            "feedback_buffer_size": len(self._feedback_buffer),
            "trigger_count": self._trigger_count,
            "last_train_step": self._last_train_step,
        }
