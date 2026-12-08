# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""统一强化学习系统模块 - Unified RL

深度自强化学习统一框架，整合:
  - 策略梯度: PPO + A2C + DQN + Q-Learning
  - 内在动机: 好奇心 + 授权量 + 计数基 + 信息增益
  - 分层强化: 选项框架 + 子目标发现
  - 经验回放: 优先回放 + N-Step + 离线数据集
  - 与自演化架构集成: 奖励信号 → 进化适应度
"""

from __future__ import annotations

import torch
import torch.nn as nn
import logging
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field

from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
from common.L1_0_definitions.types.reinforcement.unified_rl_types import UnifiedRLConfig

logger = logging.getLogger("UnifiedRLSystem")

from .algorithms.agents import QLearningAgent, DQNAgent, PolicyGradientAgent
from .buffer import (
    ReplayBuffer, PrioritizedReplayBuffer, NStepBuffer,
    OfflineDataset, ReservoirBuffer,
)
from .algorithms.policy_optimization import (
    PPOAgent, ActorCriticNetwork, PPOConfig, RolloutBuffer,
)
from .algorithms.a2c_agent import A2CAgent
from .motivation.intrinsic_reward import (
    IntrinsicRewardSystem, IntrinsicRewardConfig,
    InverseDynamicsModel, ForwardDynamicsModel,
)
from .motivation.intrinsic_estimators import (
    CountBasedExploration, EmpowermentEstimator, InformationGainEstimator,
)
from .hierarchical_rl import (
    OptionController, SubgoalDiscovery, Subgoal, Option,
)


class UnifiedRL(nn.Module):
    """统一强化学习核心可训练模块

    提供可微的 policy_head + value_head，支持完整的
    policy_loss + value_loss 训练循环。

    用法:
        rl = UnifiedRL(state_dim=16, n_actions=4)
        action_logits, value = rl(state)
        result = rl.train_step(state, action, reward, next_state, optimizer)
    """

    # Phase 11: 自动训练接入 — 桥接训练方法
    _tiandao_meta = {
        "name": "unified_rl_system",
        "trainable": True,
        "train_method": "train_sensory_step",
        "call_method": "forward",
        "call_interval": 1,
        "train_interval": 1,
    }

    def __init__(self, state_dim: int = 128, n_actions: int = 10,
                 hidden_dim: int = 128,
                 config: Optional[UnifiedRLConfig] = None,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim

        # 兼容旧 config 接口
        if config is not None:
            self.state_dim = config.state_dim
            self.n_actions = config.action_dim
            self.config = config
        else:
            self.config = None

        # 可训练 nn.Parameter
        self.policy_weight = nn.Parameter(torch.tensor(1.0))
        self.value_weight = nn.Parameter(torch.tensor(0.5))
        self.exploration_rate = nn.Parameter(torch.tensor(0.1))

        # 网络层
        self.state_encoder = nn.Linear(self.state_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, self.n_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """可微前向传播

        Args:
            state: 状态向量 (state_dim,) 或 (B, state_dim)

        Returns:
            action_logits: (n_actions,) 或 (B, n_actions)
            value: (1,) 或 (B, 1)
        """
        squeeze = False
        if state.dim() == 1:
            state = state.unsqueeze(0)
            squeeze = True
        h = torch.relu(self.state_encoder(state))
        action_logits = torch.softmax(self.policy_head(h), dim=-1)
        value = self.value_head(h)
        if squeeze:
            action_logits = action_logits.squeeze(0)
            value = value.squeeze(0)
        return action_logits, value

    def train_step(self, state: torch.Tensor, action: int,
                   reward: float, next_state: torch.Tensor,
                   optimizer: torch.optim.Optimizer,
                   gamma: float = 0.99) -> Dict[str, Any]:
        """单步训练

        Args:
            state: 当前状态
            action: 执行的动作索引
            reward: 获得的奖励
            next_state: 下一状态
            optimizer: 外部优化器
            gamma: 折扣因子

        Returns:
            包含 loss 等指标的字典
        """
        self.train()

        action_logits, value = self.forward(state)
        with torch.no_grad():
            _, next_value = self.forward(next_state)

        # TD target
        td_target = float(reward) + gamma * next_value.item()
        value_loss = nn.functional.mse_loss(value, torch.tensor(td_target).expand_as(value))

        # Policy loss (REINFORCE with baseline)
        log_prob = torch.log(action_logits[action] + 1e-8)
        advantage = td_target - value.detach().item()
        policy_loss = -log_prob * advantage

        # Exploration regularization
        entropy = -(action_logits * torch.log(action_logits + 1e-8)).sum()
        exploration_loss = -self.exploration_rate * entropy

        total_loss = (self.policy_weight * policy_loss
                      + self.value_weight * value_loss
                      + exploration_loss)
        # P204: backward 只在 optimizer 提供时执行（支持联合训练统一 backward）
        if optimizer is not None:
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        return {
            "loss": total_loss,  # P204: 返回 tensor loss
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy.item()),
        }

    def train_sensory_step(self, sensory: torch.Tensor,
                           reward: Optional[float] = None) -> Dict[str, Any]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督桥接训练：用 sensory 作为 state，构造 reward 信号训练 value head。

        Phase 11 改进：接收真实 reward 信号（基于 ECI/dopamine/GWT），
        若未提供则回退到 mock reward（基于激活强度）。

        策略：
          1. forward(state) → (action_logits, value)
          2. reward 优先使用传入的真实信号，否则回退到 mock
          3. value loss = MSE(value, reward) — 训练 value 估计能力
          4. 探索正则 = -entropy(action_logits) — 鼓励策略多样性
        """
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        # 适配输入维度
        if sensory.shape[-1] < self.state_dim:
            pad = torch.zeros(sensory.shape[0], self.state_dim - sensory.shape[-1],
                              device=device)
            state_input = torch.cat([sensory, pad], dim=-1)
        else:
            state_input = sensory[:, :self.state_dim]

        action_logits, value = self.forward(state_input)

        # Phase 11: 优先使用真实 reward 信号，回退到 mock reward
        if reward is not None:
            target_reward = torch.full_like(value, float(reward))
        else:
            # mock reward：基于特征激活强度（高激活=高奖励）
            h = torch.relu(self.state_encoder(state_input))
            target_reward = h.mean(dim=-1, keepdim=True).detach()
        value_loss = nn.functional.mse_loss(value, target_reward)

        # 鼓励策略熵（探索）
        entropy = -(action_logits * torch.log(action_logits + 1e-8)).sum(dim=-1).mean()
        policy_loss = -entropy * 0.01  # 小权重探索 bonus

        total_loss = value_loss + policy_loss

        return {
            "value_loss": total_loss,
            "activation": h,
        }

    def act(self, state: torch.Tensor, eval_mode: bool = False) -> int:
        """选择动作（兼容接口）"""
        action_logits, _ = self.forward(state)
        if eval_mode:
            return action_logits.argmax().item()
        dist = torch.distributions.Categorical(action_logits)
        return dist.sample().item()

    def evaluate(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """评估接口（兼容）"""
        return self.forward(state)


    # ==================================================================
    # P179 标准TrainableComponent接口适配
    # ==================================================================

    def get_trainable_params(self):
        """获取可训练参数列表"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "unified_rl"

    def get_train_config(self):
        """[P372] 获取训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name="unified_rl",
            enabled=True,
            learning_rate=0.001,
            weight_decay=0.0,
            freeze=False,
            grad_clip=1.0,
            loss_weight=1.0,
        )

    def is_trainable(self) -> bool:
        """是否可训练"""
        return True

    def train_step(self, batch: dict, global_step: int):
        """[P372] 标准 train_step 适配器，包装 train_step_standard 的 tuple 返回值"""
        from common.L1_0_definitions.trainer_types import TrainStepResult
        result = self.train_step_standard(batch, global_step)
        if isinstance(result, tuple) and len(result) == 2:
            loss, metrics = result
            return TrainStepResult(
                loss=loss,
                metrics=metrics,
                auxiliary_losses={},
            )
        return result

    def train_step_standard(self, batch: dict, global_step: int):
        """标准训练步接口适配"""
        import torch
        state = batch.get("state")
        if state is None:
            state = batch.get("brain_state")
        if state is None:
            return torch.tensor(0.0, requires_grad=True), {"status": "no_input"}
        if state.dim() == 1:
            state = state.unsqueeze(0)
        # 适配输入维度到 state_dim
        if state.shape[-1] < self.state_dim:
            pad = torch.zeros(state.shape[0], self.state_dim - state.shape[-1], device=state.device)
            state = torch.cat([state, pad], dim=-1)
        else:
            state = state[:, :self.state_dim]

        next_state = batch.get("next_state", state.detach())
        if next_state.dim() == 1:
            next_state = next_state.unsqueeze(0)
        if next_state.shape[-1] < self.state_dim:
            pad = torch.zeros(next_state.shape[0], self.state_dim - next_state.shape[-1], device=next_state.device)
            next_state = torch.cat([next_state, pad], dim=-1)
        else:
            next_state = next_state[:, :self.state_dim]

        reward = batch.get("reward", 0.5)
        # [P207] 修复：reward 可能是多元素 tensor，需安全转 float
        if isinstance(reward, torch.Tensor):
            if reward.numel() == 1:
                reward = float(reward.item())
            else:
                reward = float(reward.mean().item())
        else:
            reward = float(reward)

        # forward → action_logits, value
        action_logits, value = self.forward(state)
        with torch.no_grad():
            _, next_value = self.forward(next_state)
            target_value = reward + 0.99 * next_value

        # Value loss（连接 value_head）
        value_loss = torch.nn.functional.mse_loss(value, target_value)

        # Policy loss（连接 policy_head + policy_weight）
        entropy = -(action_logits * torch.log(action_logits + 1e-8)).sum(dim=-1).mean()
        policy_loss = -entropy * 0.01

        # Exploration loss（连接 exploration_rate）
        exploration_loss = -self.exploration_rate * entropy

        # 总损失：用 policy_weight 和 value_weight 加权，确保所有标量参数在计算图中
        total_loss = self.policy_weight * policy_loss + self.value_weight * value_loss + exploration_loss

        return total_loss, {
            "rl_value_loss": float(value_loss.item()),
            "rl_policy_loss": float(policy_loss.item()),
            "rl_entropy": float(entropy.item()),
            "status": "trained",
        }

class _LegacyRLSystem(nn.Module, BaseModule):
    """旧版 UnifiedRLSystem 的完整系统（含算法/缓冲区/分层等）

    保留原有的 config 驱动构建逻辑，内部使用 UnifiedRL 作为可训练核心。
    """

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'state_encoder',
                'type': 'Linear',
                'args': {'in_features': '${state_dim}', 'out_features': 128}
            },
            {
                'name': 'hidden_layer',
                'type': 'Linear',
                'args': {'in_features': 128, 'out_features': 128}
            },
            {
                'name': 'value_head',
                'type': 'Linear',
                'args': {'in_features': 128, 'out_features': 1}
            },
        ]

    def __init__(self, config: Optional[UnifiedRLConfig] = None,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        self.config = config or UnifiedRLConfig()
        self.algorithms: Dict[str, Any] = {}

        self.state_dim = self.config.state_dim
        self.action_dim = self.config.action_dim

        self._build_algorithm()
        self._build_buffers()
        self._build_intrinsic_reward()
        self._build_hierarchical()

        self._total_steps = 0
        self._episode_reward = 0.0
        self._episode_count = 0
        self._train_history: List[Dict[str, float]] = []

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")
        context = {
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
        }
        ModuleBuilder.build_layers(self, layer_config, context=context)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.relu(self.state_encoder(x))
        h = torch.relu(self.hidden_layer(h))
        value = self.value_head(h)
        return h, value

    _tiandao_meta = {
        "name": "unified_rl_system",
        "trainable": True,
        "train_method": "train_sensory_step",
        "call_method": "forward",
        "call_interval": 1,
        "train_interval": 1,
    }

    def train_sensory_step(self, sensory: torch.Tensor,
                           reward: Optional[float] = None) -> Dict[str, Any]:
        """自监督桥接训练：用 sensory 作为 state，构造 reward 信号训练 value head。

        Phase 11 改进：接收真实 reward 信号（基于 ECI/dopamine/GWT），
        若未提供则回退到 mock reward（基于激活强度）。

        策略：
          1. forward(state) → (h, value)
          2. reward 优先使用传入的真实信号，否则回退到 mock（h 均值）
          3. value loss = MSE(value, reward) — 训练 value 估计能力
          4. 探索正则 = -entropy(action_logits) — 鼓励策略多样性
        """
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        # 适配输入维度
        if sensory.shape[-1] < self.state_dim:
            pad = torch.zeros(sensory.shape[0], self.state_dim - sensory.shape[-1],
                              device=device)
            state_input = torch.cat([sensory, pad], dim=-1)
        else:
            state_input = sensory[:, :self.state_dim]

        h, value = self.forward(state_input)

        # Phase 11: 优先使用真实 reward 信号，回退到 mock reward
        if reward is not None:
            target_reward = torch.full_like(value, float(reward))
        else:
            # mock reward：基于特征激活强度（高激活=高奖励）
            target_reward = h.mean(dim=-1, keepdim=True).detach()
        value_loss = nn.functional.mse_loss(value, target_reward)

        # 如果有 PPO agent 的 torch 参数，也训练 action logits
        policy_loss = torch.tensor(0.0, device=device)
        if hasattr(self, 'agent') and hasattr(self.agent, 'forward'):
            try:
                action_logits, _ = self.agent.forward(state_input)
                # 鼓励策略熵（探索）
                policy_dist = torch.softmax(action_logits, dim=-1)
                entropy = -(policy_dist * torch.log(policy_dist + 1e-8)).sum(dim=-1).mean()
                policy_loss = -entropy * 0.01  # 小权重探索 bonus
            except Exception as e:
                logger.warning("train_sensory_step 执行失败: %s", e)

        total_loss = value_loss + policy_loss

        return {
            "value_loss": total_loss,
            "activation": h,
        }

    def _build_algorithm(self):
        """构建核心 RL 算法"""
        algo = self.config.algorithm.lower()

        if algo == "ppo":
            cfg = self.config.ppo_config or PPOConfig(
                lr=self.config.learning_rate,
                gamma=self.config.gamma,
            )
            self.agent = PPOAgent(self.state_dim, self.action_dim, cfg)
        elif algo == "a2c":
            self.agent = A2CAgent(
                self.state_dim, self.action_dim,
                learning_rate=self.config.learning_rate,
                gamma=self.config.gamma,
            )
        elif algo == "dqn":
            self.agent = DQNAgent(
                self.state_dim, self.action_dim,
                learning_rate=self.config.learning_rate,
                gamma=self.config.gamma,
            )
        elif algo == "q_learning":
            self.agent = QLearningAgent(
                self.state_dim, self.action_dim,
                learning_rate=self.config.learning_rate,
                gamma=self.config.gamma,
            )
        elif algo == "policy_gradient":
            self.agent = PolicyGradientAgent(
                self.state_dim, self.action_dim,
                learning_rate=self.config.learning_rate,
                gamma=self.config.gamma,
            )
        else:
            self.agent = PPOAgent(self.state_dim, self.action_dim)

        self.algorithms[algo] = self.agent

    def _build_buffers(self):
        """构建经验回放缓冲区"""
        if self.config.use_prioritized_replay:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=self.config.buffer_capacity)
        else:
            self.replay_buffer = ReplayBuffer(
                capacity=self.config.buffer_capacity)

        if self.config.use_n_step:
            self.n_step_buffer = NStepBuffer(
                n_step=self.config.n_step,
                gamma=self.config.gamma,
                main_buffer=self.replay_buffer
                    if not self.config.use_prioritized_replay else None,
                capacity=self.config.buffer_capacity,
            )
        else:
            self.n_step_buffer = None

        self.offline_dataset = OfflineDataset(capacity=self.config.buffer_capacity * 10)

    def _build_intrinsic_reward(self):
        """构建内在动机奖励系统"""
        if self.config.use_intrinsic_reward:
            cfg = self.config.intrinsic_config or IntrinsicRewardConfig(
                reward_scale=self.config.intrinsic_weight,
            )
            self.intrinsic_reward = IntrinsicRewardSystem(
                self.state_dim, self.action_dim, cfg)
        else:
            self.intrinsic_reward = None

    def _build_hierarchical(self):
        """构建分层强化学习"""
        if self.config.use_hierarchical:
            self.option_controller = OptionController(
                self.state_dim, self.action_dim,
                n_options=self.config.n_options,
                lr=self.config.learning_rate,
                gamma=self.config.gamma,
            )
            self.subgoal_discovery = SubgoalDiscovery(
                self.state_dim, n_subgoals=self.config.n_options)
        else:
            self.option_controller = None
            self.subgoal_discovery = None

    def register_algorithm(self, name: str, algorithm: Any):
        """注册自定义算法"""
        self.algorithms[name] = algorithm

    def get_action(self, state, eval_mode: bool = False) -> int:
        """选择动作

        Args:
            state: 当前状态
            eval_mode: 是否评估模式 (贪心)

        Returns:
            动作索引
        """
        if self.option_controller is not None:
            return self.option_controller.get_action(state)

        if eval_mode and hasattr(self.agent, 'get_action_eval'):
            return self.agent.get_action_eval(state)

        return self.agent.get_action(state)

    def step(self, state) -> Tuple[int, float, float]:
        """执行一步并收集 PPO 所需信息

        Returns:
            (action, log_prob, value)
        """
        if hasattr(self.agent, 'step'):
            return self.agent.step(state)
        action = self.agent.get_action(state)
        return action, 0.0, 0.0

    def observe(self, state, action: int, reward: float,
                next_state, done: bool) -> Dict[str, float]:
        """观察一步 transition 并存储

        Returns:
            奖励分解字典
        """
        self._total_steps += 1
        self._episode_reward += reward

        reward_dict = {
            'extrinsic': float(reward),
            'total': float(reward),
        }

        if self.intrinsic_reward is not None:
            reward_dict = self.intrinsic_reward.compute_reward(
                state, action, next_state,
                extrinsic_reward=reward,
                lr=self.config.learning_rate * 0.1,
            )
            total_reward = reward_dict['total']
        else:
            total_reward = reward

        if self.subgoal_discovery is not None:
            self.subgoal_discovery.observe_state(next_state)
            subgoal_reward = self.subgoal_discovery.reward_for_subgoal(next_state)
            total_reward += subgoal_reward
            reward_dict['subgoal'] = float(subgoal_reward)

        if self.n_step_buffer is not None:
            self.n_step_buffer.push(state, action, total_reward, next_state, done)
        elif hasattr(self.replay_buffer, 'push'):
            self.replay_buffer.push(state, action, total_reward, next_state, done)

        if self.option_controller is not None:
            self.option_controller.observe(state, action, total_reward, next_state, done)

        if isinstance(self.agent, PPOAgent):
            _, log_prob, value = self.step(state)
            self.agent.store_transition(
                state, action, total_reward, log_prob, value, done)
        elif isinstance(self.agent, (DQNAgent, QLearningAgent)):
            self.agent.update(state, action, total_reward, next_state, done)
        elif isinstance(self.agent, A2CAgent):
            self.agent.update(state, action, total_reward, next_state, done)

        self.offline_dataset.add(state, action, total_reward, next_state, done)

        if done:
            self._episode_count += 1
            self._episode_reward = 0.0

        return reward_dict

    def update(self, last_value: float = 0.0) -> Dict[str, float]:
        """执行一次训练更新

        Returns:
            训练指标字典
        """
        metrics: Dict[str, float] = {}

        if isinstance(self.agent, PPOAgent):
            ppo_metrics = self.agent.update(last_value=last_value)
            metrics.update(ppo_metrics)

        if self.intrinsic_reward is not None:
            intrinsic_stats = self.intrinsic_reward.get_stats()
            metrics.update(intrinsic_stats)

        metrics['total_steps'] = float(self._total_steps)
        metrics['episode_count'] = float(self._episode_count)
        metrics['buffer_size'] = float(len(self.replay_buffer))

        return metrics

    def train_step_legacy(self, algorithm_name: str, data: Dict[str, Any]) -> Dict[str, Any]:

        import warnings as _w; _w.warn(f"[P360] train_step_legacy() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """执行指定算法的训练步骤 (兼容旧接口)"""
        if algorithm_name in self.algorithms:
            return self.algorithms[algorithm_name].update(data)
        return {}

    def get_offline_dataset(self) -> OfflineDataset:
        """获取离线数据集 (用于离线 RL 训练)"""
        return self.offline_dataset

    def set_intrinsic_weight(self, weight: float):
        """动态调整内在奖励权重"""
        if self.intrinsic_reward is not None:
            self.intrinsic_reward.config.reward_scale = weight

    def get_stats(self) -> Dict[str, Any]:
        """获取完整统计信息"""
        stats = {
            'total_steps': self._total_steps,
            'episode_count': self._episode_count,
            'buffer_size': len(self.replay_buffer),
            'offline_size': len(self.offline_dataset),
            'algorithm': self.config.algorithm,
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
        }

        if self.intrinsic_reward is not None:
            stats['intrinsic_stats'] = self.intrinsic_reward.get_stats()

        if self.subgoal_discovery is not None:
            stats['n_subgoals'] = len(self.subgoal_discovery.subgoals)

        return stats


# 兼容别名：保持旧名可用
UnifiedRLSystem = UnifiedRL
