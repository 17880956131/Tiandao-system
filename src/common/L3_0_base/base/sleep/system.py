# -*- coding: utf-8 -*-
"""
睡眠系统基类 — 记忆巩固 + 突触缩放 + 离线回放

对应人脑：睡眠-清醒循环中的记忆巩固机制
  - 慢波睡眠(SWS): 突触缩放 — 不重要权重衰减，重要权重保护
  - REM 睡眠: 海马→皮层记忆回放 — 情景记忆巩固为语义记忆
  - 清醒: 正常学习 + 经验积累

算法对应：
  - EWC (Elastic Weight Consolidation, Kirkpatrick et al. 2017 PNAS)
    Fisher 信息矩阵标记重要权重 → 睡眠期保护重要、衰减次要
  - Synaptic Intelligence (SI, Zenke et al. 2017 ICML)
    路径积分累积"重要度" → 睡眠期按重要度缩放
  - Generative Replay (Shin et al. 2017 NeurIPS)
    VAE/生成器从旧数据分布生成假样本 → 回放→巩固

所有睡眠系统（记忆巩固、回放、衰减等）都应继承自此基类。
"""
from __future__ import annotations

import numpy as np
import time
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..module.module import BaseModule


@dataclass
class WeightImportance:
    """单个权重的"重要度" — EWC 核心数据结构"""
    value: np.ndarray = None         # 权重当前值
    reference: np.ndarray = None     # 权重参考值（任务完成时的快照）
    fisher: np.ndarray = None        # Fisher 信息矩阵（对角近似）
    path_integral: np.ndarray = None # SI 路径积分累积

    def to_protection_mask(self, threshold_multiplier: float = 1.0) -> np.ndarray:
        """生成保护掩码：fisher 高的权重受保护"""
        if self.fisher is None:
            return np.zeros_like(self.value)
        threshold = np.mean(self.fisher) * threshold_multiplier
        return (self.fisher > threshold).astype(np.float32)


@dataclass
class SleepCycleState:
    """睡眠循环状态"""
    cycle: int = 0
    phase: str = "awake"           # awake | nrem | rem
    awake_ticks: int = 0
    sleep_duration: int = 20       # 每轮睡眠持续 tick 数
    awake_threshold: int = 100     # 清醒多少 tick 后触发睡眠
    is_sleeping: bool = False
    total_replays: int = 0
    total_pruned: int = 0
    last_sleep_time: float = field(default_factory=time.time)


class BaseSleepSystem(BaseModule):
    """睡眠系统基类 — 统一记忆巩固接口

    子类必须实现：
      - _consolidate_weights(): EWC/SI 权重保护 + 衰减
      - _replay_memories(): 生成回放样本
      - _prune_synapses(): 无用连接清除

    自动睡眠-清醒循环：
      每 awake_threshold 个 tick → 触发睡眠 → NREM(缩放) → REM(回放) → 清醒
    """

    def __init__(self, name: str = "BaseSleepSystem",
                 config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._cycle: SleepCycleState = SleepCycleState(
            sleep_duration=self.config.get("sleep_duration", 20),
            awake_threshold=self.config.get("awake_threshold", 100),
        )
        self._weight_importance: Dict[str, WeightImportance] = {}
        self._ewc_lambda: float = self.config.get("ewc_lambda", 0.1)
        self._decay_rate: float = self.config.get("decay_rate", 0.9)
        self._prune_threshold: float = self.config.get("prune_threshold", 0.001)

        # 经验缓冲（清醒期积累）
        self._experience_buffer: List[Tuple[np.ndarray, np.ndarray]] = []
        self._max_buffer_size: int = self.config.get("max_buffer_size", 1000)

    # ═══════════════════════════════════════════
    # 公共接口 — 自动循环
    # ═══════════════════════════════════════════

    def tick(self) -> str:
        """一个时间步。自动管理清醒-睡眠循环。

        Returns:
            当前阶段名称: 'awake' | 'nrem' | 'rem'
        """
        if not self._initialized:
            self.initialize()

        c = self._cycle

        if c.is_sleeping:
            c.sleep_duration -= 1
            if c.sleep_duration <= 0:
                self._wake_up()
                c.is_sleeping = False
                c.phase = "awake"
                c.awake_ticks = 0
                return "awake"
            elif c.phase == "nrem":
                self._consolidate_weights()
                self._prune_synapses()
                return "nrem"
            else:
                self._replay_memories()
                return "rem"
        else:
            c.awake_ticks += 1
            if c.awake_ticks >= c.awake_threshold:
                self._enter_sleep()
                c.is_sleeping = True
                c.cycle += 1
                return c.phase
            return "awake"

    def store_experience(self, state: np.ndarray, target: np.ndarray):
        """在清醒期累积经验"""
        if not self._cycle.is_sleeping:
            self._experience_buffer.append((state.copy(), target.copy()))
            if len(self._experience_buffer) > self._max_buffer_size:
                self._experience_buffer = self._experience_buffer[-self._max_buffer_size:]

    def register_weights(self, name: str, weights: np.ndarray,
                         fisher: Optional[np.ndarray] = None):
        """注册一组权重供睡眠期管理"""
        self._weight_importance[name] = WeightImportance(
            value=weights.copy(),
            reference=weights.copy() if fisher is None else weights.copy(),
            fisher=fisher if fisher is not None else np.ones_like(weights) * 0.01,
        )
        self._update_fisher(name)

    def _update_fisher(self, name: str):
        """更新 Fisher 信息矩阵 — 子类可重写"""
        wi = self._weight_importance.get(name)
        if wi is None:
            return
        # 默认：与当前权重绝对值成正比（简化版 Fisher 估计）
        wi.fisher = np.abs(wi.value) + 1e-8

    def force_sleep(self):
        """强制进入睡眠"""
        self._enter_sleep()
        self._cycle.is_sleeping = True

    def force_wake(self):
        """强制唤醒"""
        self._wake_up()
        self._cycle.is_sleeping = False
        self._cycle.phase = "awake"
        self._cycle.awake_ticks = 0

    def get_state_snapshot(self) -> Dict[str, Any]:
        c = self._cycle
        return {
            "cycle": c.cycle,
            "phase": c.phase,
            "is_sleeping": c.is_sleeping,
            "awake_ticks": c.awake_ticks,
            "total_replays": c.total_replays,
            "total_pruned": c.total_pruned,
            "registered_weights": len(self._weight_importance),
            "buffer_size": len(self._experience_buffer),
        }

    # ═══════════════════════════════════════════
    # 内部循环
    # ═══════════════════════════════════════════

    def _enter_sleep(self):
        self._cycle.phase = "nrem"
        self.logger.debug("进入睡眠: cycle=%d", self._cycle.cycle)

    def _wake_up(self):
        self.logger.debug("唤醒: replays=%d pruned=%d",
                         self._cycle.total_replays, self._cycle.total_pruned)

    # ═══════════════════════════════════════════
    # 子类必须实现
    # ═══════════════════════════════════════════

    @abstractmethod
    def _consolidate_weights(self):
        """NREM: 权重巩固 — EWC/SI 保护重要权重 + 衰减不重要权重"""
        ...

    @abstractmethod
    def _replay_memories(self):
        """REM: 记忆回放 — 生成样本回放旧知识"""
        ...

    @abstractmethod
    def _prune_synapses(self):
        """突触修剪 — 清除阈值以下的无用连接"""
        ...


__all__ = [
    "BaseSleepSystem",
    "WeightImportance",
    "SleepCycleState",
]
