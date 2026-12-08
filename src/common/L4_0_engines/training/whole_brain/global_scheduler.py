# -*- coding: utf-8 -*-
"""
[P354 合并版] GlobalScheduler — 全局统一调度器（门面层）

设计：
  - 门面层：提供统一的调度入口 API
  - 底层委托：硬件感知间隔 → AdaptiveIntervalMixin
  - 全局单例：整个进程只有一个调度器
  - 薄壳：不重复实现已有功能，只做协调和路由

职责：
  1. 统一调度入口：用户交互让位、反馈缓冲触发
  2. 硬件感知间隔：委托给 AdaptiveIntervalMixin
  3. 全局节奏控制：推理/训练/做梦的节奏协调
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("GlobalScheduler")


class GlobalScheduler:
    """[P354 合并版] 全局统一调度器（门面层）

    注意：这是合并后的精简版本。
    硬件感知间隔调度已迁移到 AdaptiveIntervalMixin，
    本类只保留全局调度入口和独有功能。

    独有功能：
    - 用户交互让位（record_interaction / is_deferred_by_interaction）
    - 反馈缓冲触发训练（add_feedback / should_trigger_training）
    - 全局节奏状态机（inference / online_learn / train / dream）
    """

    def __init__(
        self,
        enabled: bool = True,
        online_learn_interval_steps: int = 8,
        train_trigger_threshold: int = 10,
        dream_interval_steps: int = 50,
        defer_after_interaction_s: float = 30,
    ):
        self.enabled = enabled
        self.online_learn_interval_steps = online_learn_interval_steps
        self.train_trigger_threshold = train_trigger_threshold
        self.dream_interval_steps = dream_interval_steps
        self.defer_after_interaction_s = defer_after_interaction_s

        # 运行状态
        self._step_count = 0
        self._last_interaction_at = 0.0
        self._feedback_buffer: list = []
        self._current_mode = "inference"
        self._schedule_stats = {
            "inference_steps": 0,
            "online_learn_steps": 0,
            "train_steps": 0,
            "dream_steps": 0,
            "deferred_by_interaction": 0,
        }

        # 底层引擎引用（可选，用于委托硬件感知调度）
        self._engine = None

        logger.info(
            "GlobalScheduler（门面版）初始化: enabled=%s, online_interval=%d, dream_interval=%d",
            enabled, online_learn_interval_steps, dream_interval_steps,
        )

    def attach_engine(self, engine):
        """绑定底层训练引擎（用于委托 AdaptiveIntervalMixin 的硬件感知调度）"""
        self._engine = engine
        logger.debug("GlobalScheduler: 已绑定底层训练引擎")

    # ── 用户交互让位 ──────────────────────────────────────────────────
    def record_interaction(self):
        """记录用户交互事件（服务优先，训练让位）"""
        self._last_interaction_at = time.time()
        logger.debug("用户交互记录，训练让位 %.0fs", self.defer_after_interaction_s)

    def is_deferred_by_interaction(self) -> bool:
        """检查是否因用户交互而训练让位"""
        if self._last_interaction_at == 0:
            return False
        elapsed = time.time() - self._last_interaction_at
        return elapsed < self.defer_after_interaction_s

    # ── 反馈缓冲触发训练 ──────────────────────────────────────────────
    def add_feedback(self, feedback: Any):
        """添加反馈到缓冲区"""
        self._feedback_buffer.append(feedback)
        if len(self._feedback_buffer) > self.train_trigger_threshold * 2:
            self._feedback_buffer = self._feedback_buffer[-self.train_trigger_threshold:]

    def should_trigger_training(self) -> bool:
        """判断是否应该触发批量训练"""
        if not self.enabled:
            return False
        if self.is_deferred_by_interaction():
            return False
        return len(self._feedback_buffer) >= self.train_trigger_threshold

    def consume_feedback(self) -> list:
        """消费反馈缓冲区"""
        fb = self._feedback_buffer.copy()
        self._feedback_buffer.clear()
        return fb

    # ── 全局节奏控制 ──────────────────────────────────────────────────
    def should_online_learn(self, step: int = None) -> bool:
        """判断是否应该在线学习（单步训练）"""
        if not self.enabled:
            return False
        step = step if step is not None else self._step_count
        if self.is_deferred_by_interaction():
            self._schedule_stats["deferred_by_interaction"] += 1
            return False
        return step % self.online_learn_interval_steps == 0

    def should_dream(self, step: int = None) -> bool:
        """判断是否应该进入做梦模式"""
        if not self.enabled:
            return False
        step = step if step is not None else self._step_count
        if self.is_deferred_by_interaction():
            return False
        return step % self.dream_interval_steps == 0

    def tick(self, step: int = None) -> Dict[str, Any]:
        """每步调度入口

        Returns:
            调度决策字典
        """
        self._step_count += 1
        step = step if step is not None else self._step_count

        if self.should_dream(step):
            self._current_mode = "dream"
            self._schedule_stats["dream_steps"] += 1
        elif self.should_trigger_training():
            self._current_mode = "train"
            self._schedule_stats["train_steps"] += 1
        elif self.should_online_learn(step):
            self._current_mode = "online_learn"
            self._schedule_stats["online_learn_steps"] += 1
        else:
            self._current_mode = "inference"
            self._schedule_stats["inference_steps"] += 1

        return {
            "step": step,
            "mode": self._current_mode,
            "should_train": self._current_mode in ("train", "online_learn"),
            "should_dream": self._current_mode == "dream",
            "deferred": self.is_deferred_by_interaction(),
        }

    def get_stats(self) -> Dict[str, Any]:
        """获取调度统计"""
        return {
            "enabled": self.enabled,
            "step_count": self._step_count,
            "current_mode": self._current_mode,
            "feedback_buffer_size": len(self._feedback_buffer),
            "stats": self._schedule_stats,
        }


# 全局单例
_global_scheduler: Optional[GlobalScheduler] = None


def get_global_scheduler() -> GlobalScheduler:
    """获取全局调度器单例"""
    global _global_scheduler
    if _global_scheduler is None:
        _global_scheduler = GlobalScheduler()
    return _global_scheduler


def reset_global_scheduler():
    """重置全局调度器（仅用于测试）"""
    global _global_scheduler
    _global_scheduler = None
