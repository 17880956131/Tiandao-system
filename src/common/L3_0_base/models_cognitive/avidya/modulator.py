# -*- coding: utf-8 -*-
"""AvidyaModulator — 无明慢变量调制器

引入全局认知刚度调制信号（avidya，0.05~0.95），
作为跨模块的全局衰减系数，调节：
  - plasticity decay
  - exploration noise
  - learning rate

物理意义：
  - 高无明（0.80~0.95）：固着于既有模式，保守
  - 低无明（0.05~0.20）：开放探索，快速学习

工程证据（VideoChat3）：
  三状态流式感知是本方案的离散近似：
  - Silence = 高无明（固着，最低资源）
  - Standby = 中无明（平衡探索与利用）
  - Response = 低无明（开放响应）

慢变量约束：变化率 < 0.01/tick（无剧烈跳变）
"""
from __future__ import annotations

import logging
import time as time_module
from collections import deque
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from common.L3_0_base import BaseModule


logger = logging.getLogger("AvidyaModulator")


class AvidyaState(str, Enum):
    """无明状态枚举（离散化，用于日志和可视化）"""
    HIGH_OPENNESS = "high_openness"      # 0.05~0.20
    NORMAL_LEARNING = "normal_learning"  # 0.20~0.50
    CONSERVATIVE = "conservative"        # 0.50~0.80
    HIGH_FIXATION = "high_fixation"      # 0.80~0.95


class AvidyaModulator(BaseModule):
    """无明慢变量调制器

    职责：
    1. 维护 0.05~0.95 的全局认知刚度信号
    2. 作为慢变量，变化率 < 0.01/tick
    3. 根据任务不匹配度/表现稳定性自动调节
    4. 接入 plasticity 字典和波传播衰减系数
    5. 提供手动模式切换接口

    用法：
        modulator = AvidyaModulator()
        modulator.set_avidya(0.3)  # 手动设置
        decay_scale = modulator.get_decay_scale()  # 获取衰减系数
        modulator.update(task_mismatch=0.5, performance_stability=0.8)  # 自动更新
    """

    # 无明边界值
    MIN_AVIDYA = 0.05
    MAX_AVIDYA = 0.95

    # 状态区间边界
    BOUNDARY_OPENNESS = 0.20
    BOUNDARY_NORMAL = 0.50
    BOUNDARY_CONSERVATIVE = 0.80

    # 慢变量约束：单步最大变化率
    MAX_CHANGE_RATE = 0.01

    def __init__(
        self,
        initial_avidya: float = 0.35,
        auto_adjust: bool = True,
        history_size: int = 100,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)

        # 当前无明值（0.05~0.95）
        self._avidya = self._clamp(initial_avidya)

        # 是否自动调节
        self.auto_adjust = auto_adjust

        # 慢变量平滑系数（指数滑动平均）
        self._smoothing_factor = 0.95

        # 上一次更新时间
        self._last_update_time: float = time_module.time()

        # 历史记录（用于分析）
        self._history: deque = deque(maxlen=history_size)

        # 自动调节参数
        self._adjustment_weights = {
            "task_mismatch": 0.4,      # 任务不匹配度权重
            "performance_stability": 0.3,  # 表现稳定性权重
            "error_rate": 0.2,         # 错误率权重
            "novelty": 0.1,            # 新颖性权重
        }

        # 统计
        self._stats = {
            "total_updates": 0,
            "manual_sets": 0,
            "auto_adjustments": 0,
            "emergency_locks": 0,
        }

        # 紧急锁模式
        self._emergency_lock: bool = False
        self._pre_emergency_avidya: Optional[float] = None

    def get_avidya(self) -> float:
        """获取当前无明值"""
        return self._avidya

    def set_avidya(self, value: float, force: bool = False) -> None:
        """设置无明值（受慢变量约束，除非 force=True）

        Args:
            value: 目标无明值（0.05~0.95）
            force: 是否强制设置（忽略慢变量约束）
        """
        if self._emergency_lock and not force:
            logger.warning("紧急锁模式，禁止修改无明值")
            return

        target = self._clamp(value)

        if force:
            self._avidya = target
        else:
            # 应用慢变量约束：单步变化不超过 MAX_CHANGE_RATE
            delta = target - self._avidya
            if abs(delta) > self.MAX_CHANGE_RATE:
                delta = self.MAX_CHANGE_RATE if delta > 0 else -self.MAX_CHANGE_RATE
            self._avidya = self._clamp(self._avidya + delta)

        self._record_history("manual")
        self._stats["manual_sets"] += 1
        logger.debug("无明值设置为: %.4f", self._avidya)

    def update(
        self,
        task_mismatch: float = 0.0,
        performance_stability: float = 0.5,
        error_rate: float = 0.0,
        novelty: float = 0.0,
    ) -> float:
        """自动更新无明值

        基于任务不匹配度和表现稳定性调整：
        - 任务不匹配度高 → 无明降低（需要更开放）
        - 表现稳定性高 → 无明升高（维持稳定）

        Args:
            task_mismatch: 任务不匹配度（0~1）
            performance_stability: 表现稳定性（0~1，高表示稳定）
            error_rate: 错误率（0~1）
            novelty: 新颖性（0~1）

        Returns:
            更新后的无明值
        """
        if not self.auto_adjust or self._emergency_lock:
            return self._avidya

        # 计算调节方向
        # 高不匹配 → 降低无明（开放）
        # 高稳定 → 提高无明（保守）
        # 高错误 → 提高无明（保守）
        # 高新颖 → 降低无明（开放）

        adjustment = 0.0

        # 任务不匹配：不匹配度高 → 降低无明
        adjustment -= task_mismatch * self._adjustment_weights["task_mismatch"]

        # 表现稳定性：稳定性高 → 提高无明
        adjustment += (performance_stability - 0.5) * 2 * self._adjustment_weights["performance_stability"]

        # 错误率：错误率高 → 提高无明（保守）
        adjustment += error_rate * self._adjustment_weights["error_rate"]

        # 新颖性：新颖性高 → 降低无明（开放）
        adjustment -= novelty * self._adjustment_weights["novelty"]

        # 应用慢变量约束
        target_change = adjustment * self.MAX_CHANGE_RATE * 2
        target_change = max(-self.MAX_CHANGE_RATE, min(self.MAX_CHANGE_RATE, target_change))

        new_avidya = self._clamp(self._avidya + target_change)

        # 指数滑动平均平滑
        self._avidya = self._smoothing_factor * self._avidya + (1 - self._smoothing_factor) * new_avidya
        self._avidya = self._clamp(self._avidya)

        self._record_history("auto", {
            "task_mismatch": task_mismatch,
            "performance_stability": performance_stability,
            "error_rate": error_rate,
            "novelty": novelty,
        })

        self._stats["auto_adjustments"] += 1
        self._stats["total_updates"] += 1

        return self._avidya

    def get_decay_scale(self) -> float:
        """获取衰减系数缩放因子

        用于 plasticity decay：
        - 高无明 → 高衰减（保守，快速遗忘新信息）
        - 低无明 → 低衰减（开放，保留新信息）

        Returns:
            衰减系数缩放因子（0.1~3.0）
        """
        # 映射：无明 0.05 → 0.1, 无明 0.50 → 1.0, 无明 0.95 → 3.0
        normalized = (self._avidya - self.MIN_AVIDYA) / (self.MAX_AVIDYA - self.MIN_AVIDYA)
        return 0.1 + normalized * 2.9

    def get_exploration_scale(self) -> float:
        """获取探索噪声缩放因子

        用于 exploration noise：
        - 高无明 → 低探索（保守）
        - 低无明 → 高探索（开放）

        Returns:
            探索噪声缩放因子（0.1~3.0）
        """
        normalized = (self._avidya - self.MIN_AVIDYA) / (self.MAX_AVIDYA - self.MIN_AVIDYA)
        # 反向映射
        return 3.0 - normalized * 2.9

    def get_learning_rate_scale(self) -> float:
        """获取学习率缩放因子

        用于 learning rate：
        - 高无明 → 低学习率（保守）
        - 低无明 → 高学习率（开放）

        Returns:
            学习率缩放因子（0.1~2.0）
        """
        normalized = (self._avidya - self.MIN_AVIDYA) / (self.MAX_AVIDYA - self.MIN_AVIDYA)
        return 2.0 - normalized * 1.9

    def get_state(self) -> AvidyaState:
        """获取离散状态"""
        if self._avidya < self.BOUNDARY_OPENNESS:
            return AvidyaState.HIGH_OPENNESS
        elif self._avidya < self.BOUNDARY_NORMAL:
            return AvidyaState.NORMAL_LEARNING
        elif self._avidya < self.BOUNDARY_CONSERVATIVE:
            return AvidyaState.CONSERVATIVE
        else:
            return AvidyaState.HIGH_FIXATION

    def enter_emergency_lock(self, target_avidya: float = 0.90) -> None:
        """进入紧急锁模式

        检测到异常/危险信号时，快速提升无明至保守状态。

        Args:
            target_avidya: 目标无明值（默认 0.90）
        """
        if self._emergency_lock:
            return

        self._pre_emergency_avidya = self._avidya
        self._avidya = self._clamp(target_avidya)
        self._emergency_lock = True

        self._stats["emergency_locks"] += 1
        logger.warning("进入紧急锁模式，无明值: %.4f", self._avidya)

    def exit_emergency_lock(self) -> None:
        """退出紧急锁模式"""
        if not self._emergency_lock:
            return

        self._emergency_lock = False
        if self._pre_emergency_avidya is not None:
            # 渐进恢复，而非直接跳回
            self._avidya = self._clamp(
                self._avidya * 0.7 + self._pre_emergency_avidya * 0.3
            )
        self._pre_emergency_avidya = None
        logger.info("退出紧急锁模式，无明值: %.4f", self._avidya)

    def is_emergency_locked(self) -> bool:
        """检查是否处于紧急锁模式"""
        return self._emergency_lock

    def get_modulated_plasticity(
        self, base_plasticity: Dict[str, float]
    ) -> Dict[str, float]:
        """获取调制后的塑性参数

        Args:
            base_plasticity: 基础塑性参数 {alpha, beta, gamma, decay, learning_rate}

        Returns:
            调制后的塑性参数
        """
        decay_scale = self.get_decay_scale()
        lr_scale = self.get_learning_rate_scale()

        modulated = dict(base_plasticity)

        # decay 受无明调制
        if "decay" in modulated:
            modulated["decay"] *= decay_scale

        # learning_rate 受无明调制
        if "learning_rate" in modulated:
            modulated["learning_rate"] *= lr_scale

        return modulated

    def get_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """获取历史记录"""
        return list(self._history)[-limit:]

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "current_avidya": self._avidya,
            "state": self.get_state().value,
            "decay_scale": self.get_decay_scale(),
            "exploration_scale": self.get_exploration_scale(),
            "learning_rate_scale": self.get_learning_rate_scale(),
            "emergency_locked": self._emergency_lock,
            "auto_adjust": self.auto_adjust,
        }

    def _clamp(self, value: float) -> float:
        """将值约束在合法范围内"""
        return max(self.MIN_AVIDYA, min(self.MAX_AVIDYA, value))

    def _record_history(self, source: str, context: Optional[Dict] = None) -> None:
        """记录历史"""
        entry = {
            "time": time_module.time(),
            "avidya": self._avidya,
            "state": self.get_state().value,
            "source": source,
        }
        if context:
            entry["context"] = context
        self._history.append(entry)

    def reset(self, initial_avidya: float = 0.35) -> None:
        """重置到初始状态"""
        self._avidya = self._clamp(initial_avidya)
        self._emergency_lock = False
        self._pre_emergency_avidya = None
        self._history.clear()
        self._stats = {k: 0 for k in self._stats}
        logger.info("无明调制器重置，初始值: %.4f", self._avidya)


# 全局单例（可选）
_global_modulator: Optional[AvidyaModulator] = None


def get_global_modulator() -> AvidyaModulator:
    """获取全局无明调制器单例"""
    global _global_modulator
    if _global_modulator is None:
        _global_modulator = AvidyaModulator()
    return _global_modulator


def set_global_modulator(modulator: AvidyaModulator) -> None:
    """设置全局无明调制器单例"""
    global _global_modulator
    _global_modulator = modulator


__all__ = [
    "AvidyaState",
    "AvidyaModulator",
    "get_global_modulator",
    "set_global_modulator",
]