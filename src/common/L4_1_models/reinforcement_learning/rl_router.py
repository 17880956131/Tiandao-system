# -*- coding: utf-8 -*-
"""混合路由组件 — RLRouter（规则优先 + PPO 兜底）

定位（P442 §3.7 / 《循环生成模型框架代码分析》要点）：生成框架的动态路由
需在确定性规则与自适应决策间取舍。本组件提供：
  - 规则优先：预置确定性路由规则（如"资源不足→音频降级 CPU"）
  - PPO 兜底：无规则覆盖时用强化学习策略选路（复用现有 PPOAgent）
  - train_step：收集路由反馈，用 PPO 更新策略（奖励 = 路由收益）

约束：P373 五项接口；规则表可配置；train_step 缺失输入零损失降级。
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("RLRouter")


class RLRouter(nn.Module):
    """混合路由（规则优先 + PPO 兜底，复用现有 PPOAgent）

    决策流：对每个输入状态，先查规则表（条件函数 → 动作）；
    无规则覆盖 → 用 PPO 策略兜底选路。
    训练：路由后收集 (state, action, reward)，用 PPOAgent.update() 更新策略。
    """

    def __init__(self, state_dim: int = 128, action_dim: int = 4,
                 ppo_agent: Optional[Any] = None,
                 rules: Optional[List[Tuple[Callable, int]]] = None):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.rules: List[Tuple[Callable, int]] = list(rules or [])
        self._stats = {"rule_hits": 0, "ppo_hits": 0, "trained_steps": 0,
                       "route_calls": 0}
        # PPO 策略（复用现有算法；未传入时延迟惰性创建）
        self._ppo_agent = ppo_agent

    def _ensure_ppo(self) -> Any:
        if self._ppo_agent is None:
            from common.L4_1_models.reinforcement_learning.algorithms.policy_optimization import (
                PPOAgent,
            )
            self._ppo_agent = PPOAgent(state_dim=self.state_dim,
                                       action_dim=self.action_dim)
        return self._ppo_agent

    # ── P373 五接口 ──
    def get_component_name(self) -> str:
        return "rl_router"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(), enabled=True,
            learning_rate=1e-4, weight_decay=1e-5, freeze=False,
            grad_clip=1.0, loss_weight=1.0,
        )

    def get_default_train_config(self):
        """[P441] 协议4方法契约：默认训练配置"""
        return self.get_train_config()

    def get_trainable_params(self):
        # PPOAgent 是 numpy 实现，无可训练 torch 参数；返回空（由 PPOAgent.update 自更新）
        return []

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        states = batch.get("routes_states")     # (N, state_dim) numpy
        rewards = batch.get("routes_rewards")   # (N,) 路由收益
        if states is None or rewards is None or len(states) == 0:
            dev = next(self.parameters()).device
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "missing_route_input"})
        agent = self._ensure_ppo()
        # 用 states 重新过一遍 PPO 收集轨迹（simplified：直接喂 reward 更新）
        for s, r in zip(states, rewards):
            action, log_prob, value = agent.step(np.asarray(s, dtype=np.float32))
            agent.store_transition(np.asarray(s, dtype=np.float32),
                                   action, float(r), log_prob, value, False)
        stats = agent.update()
        self._stats["trained_steps"] += 1
        # PPO 是 numpy 无 torch 图，loss 用 0 占位（路由收益已进 agent.update）
        dev = next(self.parameters()).device
        loss = torch.zeros(1, device=dev, requires_grad=True) * 0.0
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(stats.get("loss", 0.0)) if stats else 0.0,
                     "route_calls": self._stats["route_calls"]})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 规则管理 ──
    def add_rule(self, condition: Callable[[np.ndarray], bool], action: int) -> None:
        """添加确定性路由规则：条件函数(状态) → 动作"""
        self.rules.append((condition, int(action)))

    # ── 路由决策 ──
    def route(self, state: np.ndarray):
        """路由决策 → (来源, 动作)。来源 ∈ 'rule' / 'ppo'"""
        s = np.asarray(state, dtype=np.float32)
        self._stats["route_calls"] += 1
        for cond, action in self.rules:
            try:
                if cond(s):
                    self._stats["rule_hits"] += 1
                    return "rule", action
            except Exception as e:
                logger.debug("route 执行失败: %s", e)
                continue
        agent = self._ensure_ppo()
        self._stats["ppo_hits"] += 1
        return "ppo", int(agent.get_action(s))

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)
