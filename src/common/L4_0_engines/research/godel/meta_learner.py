# -*- coding: utf-8 -*-
"""Godel Meta Learner — 硬编码启发式 → 可学习 Meta-Policy

将 GodelDecisionEngine 的硬编码阈值决策包装为 PPO 学习的 GodelMetaPolicy。
支持混合模式：预热阶段用启发式积累经验，之后切换到 meta-policy 决策。

用法:
    learner = GodelMetaLearner(decision_engine, warmup_steps=20)
    actions = learner.decide_with_meta(snapshot)
    for a in actions:
        result = engine.execute(a)
    learner.record_outcome(utility_before, utility_after, success=True)
"""
from __future__ import annotations

import time
from collections import deque
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule

from .meta.policy import (
    GodelMetaPolicy,
    extract_meta_state,
    META_ACTION_NAMES,
    META_ACTION_DIM,
)
from .agent.orchestrator import GodelDecisionEngine, GödelAgent


class GodelMetaLearner(BaseModule):
    """硬编码启发式与可学习 meta-policy 的学习包装器

    动作映射 (action_idx → engine 动作):
      0=no_op → {"action": "no_op", "params": {}}
      1=update_lr_down → {"action": "update_learning_rate", "params": {"new_lr": ...}}
      2=update_lr_up → {"action": "update_learning_rate", "params": {"new_lr": ...}}
      3=update_hilbert_coherence → {"action": "update_hilbert_coherence", "params": {...}}
      4=update_stack_threshold → {"action": "update_stack_threshold", "params": {...}}

    混合模式:
      - 预热阶段 (step < warmup_steps): 使用原 GodelDecisionEngine 启发式，
        同时记录 (state, action_idx, reward) 训练 meta-policy
      - 学习阶段 (step >= warmup_steps): 使用 GodelMetaPolicy 选动作，
        meta 输出 no_op 时回退到启发式确保至少有一个有效动作
    """

    def __init__(
        self,
        decision_engine: GodelDecisionEngine,
        warmup_steps: int = 20,
        meta_lr: float = 1e-4,
        meta_gamma: float = 0.95,
        meta_update_freq: int = 8,
    ):
        super().__init__()
        self._engine = decision_engine
        self._meta = GodelMetaPolicy(
            lr=meta_lr, gamma=meta_gamma, update_freq=meta_update_freq,
        )
        self._warmup_steps = warmup_steps
        self._step_count = 0
        self._meta_action_count = 0
        self._heuristic_action_count = 0
        self._fallback_count = 0
        self._pending_state: Optional[np.ndarray] = None
        self._pending_action_idx: int = 0
        self._pending_utility_before: float = 0.0

    def decide_with_meta(self, snapshot) -> List[Dict[str, Any]]:
        """基于 snapshot 决定动作列表，混合启发式与 meta-policy

        Args:
            snapshot: AgentSnapshot 状态快照

        Returns:
            动作列表 [{"action": str, "params": {...}, "reason": str}, ...]
        """
        state = extract_meta_state(snapshot)
        self._step_count += 1

        if self._step_count <= self._warmup_steps:
            return self._warmup_decide(snapshot, state)

        return self._meta_decide(snapshot, state)

    def _warmup_decide(
        self, snapshot, state: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """预热阶段：使用启发式决策，同时记录动作索引用于学习"""
        actions = self._engine.decide(snapshot)
        self._heuristic_action_count += len(actions)
        mapped_idx = self._map_action_to_idx(
            actions[0]["action"] if actions else "no_op",
        )
        self._pending_state = state.copy()
        self._pending_action_idx = mapped_idx
        self._pending_utility_before = self._engine._last_utility
        return actions

    def _meta_decide(
        self, snapshot, state: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """学习阶段：使用 meta-policy 选动作，no_op/fallback 时回退启发式"""
        action_idx = self._meta.get_action(state)
        action_dict = self._action_idx_to_dict(action_idx, snapshot)

        if action_dict["action"] == "no_op":
            fallback = self._engine.decide(snapshot)
            self._fallback_count += 1
            self._pending_state = state.copy()
            self._pending_action_idx = 0
            self._pending_utility_before = self._engine._last_utility
            return fallback

        self._meta_action_count += 1
        self._pending_state = state.copy()
        self._pending_action_idx = action_idx
        self._pending_utility_before = self._engine._last_utility
        return [action_dict]

    def record_outcome(
        self, utility_after: float, success: bool = True,
    ) -> Optional[Dict[str, float]]:
        """执行动作后记录结果并训练 meta-policy

        Args:
            utility_after: 动作执行后的效用值
            success: 动作是否执行成功

        Returns:
            PPO update 结果，或无（未达到更新条件时）
        """
        if self._pending_state is None:
            return None

        reward = self._meta.compute_reward(
            self._pending_utility_before, utility_after,
            self._pending_action_idx, success,
        )
        self._meta._reward_history.append(reward)
        self._meta._total_reward += reward
        self._meta._action_counts[self._pending_action_idx] += 1
        self._engine._last_utility = utility_after

        _, log_prob, value = self._meta.step(self._pending_state)
        self._meta._ppo.store_transition(
            self._pending_state, self._pending_action_idx,
            reward, log_prob, value, False,
        )
        self._meta._step_count += 1

        result = None
        if self._meta._step_count % self._meta._update_freq == 0:
            result = self._meta.update(last_value=value)
        self._pending_state = None
        return result

    def _action_idx_to_dict(
        self, action_idx: int, snapshot,
    ) -> Dict[str, Any]:
        """将 meta-policy 动作索引映射为 engine 可执行的动作字典"""
        current_lr = float(getattr(snapshot, 'learning_rate', 0)) or 0.0003

        if action_idx == 0:
            return {"action": "no_op", "params": {},
                    "reason": "meta-policy: 保持当前策略"}
        elif action_idx == 1:
            new_lr = current_lr * 0.7
            return {"action": "update_learning_rate",
                    "params": {"new_lr": new_lr},
                    "reason": f"meta-policy: 降低学习率 {current_lr:.2e} → {new_lr:.2e}"}
        elif action_idx == 2:
            new_lr = min(current_lr * 1.15, 0.01)
            return {"action": "update_learning_rate",
                    "params": {"new_lr": new_lr},
                    "reason": f"meta-policy: 提升学习率 {current_lr:.2e} → {new_lr:.2e}"}
        elif action_idx == 3:
            return {"action": "update_hilbert_coherence",
                    "params": {"coherence_factor": 2.0},
                    "reason": "meta-policy: 增强 Hilbert 相干性"}
        elif action_idx == 4:
            ws = getattr(snapshot, 'weight_stats', {}) or {}
            health = ws.get('health_score', 100.0)
            threshold = 0.01 if health < 60.0 else 0.002
            return {"action": "update_stack_threshold",
                    "params": {"new_threshold": threshold},
                    "reason": f"meta-policy: 调整叠加阈值 → {threshold}"}
        return {"action": "no_op", "params": {},
                "reason": f"meta-policy: 未知动作索引 {action_idx}"}

    @staticmethod
    def _map_action_to_idx(action_name: str) -> int:
        """将 engine 动作名映射回 meta-policy 动作索引"""
        mapping = {
            "no_op": 0,
            "update_learning_rate": -1,
            "update_hilbert_coherence": 3,
            "update_stack_threshold": 4,
        }
        if action_name in mapping:
            return mapping[action_name]
        if action_name == "update_learning_rate":
            return 1
        if action_name in ("swap_optimizer", "explore_random"):
            return 0
        return 0

    def get_stats(self) -> Dict[str, Any]:
        """返回 meta-policy 决策统计"""
        meta_stats = self._meta.get_stats()
        return {
            "total_steps": self._step_count,
            "warmup_completed": self._step_count > self._warmup_steps,
            "meta_decisions": self._meta_action_count,
            "heuristic_decisions": self._heuristic_action_count,
            "fallback_count": self._fallback_count,
            "meta_policy": meta_stats,
            "engine_utility": self._engine._last_utility,
        }

    def set_warmup_steps(self, steps: int):
        """动态调整预热步数"""
        if steps > 0:
            self._warmup_steps = steps

    @property
    def is_learning_phase(self) -> bool:
        return self._step_count > self._warmup_steps

    @property
    def meta_policy(self) -> GodelMetaPolicy:
        return self._meta

    @property
    def decision_engine(self) -> GodelDecisionEngine:
        return self._engine
