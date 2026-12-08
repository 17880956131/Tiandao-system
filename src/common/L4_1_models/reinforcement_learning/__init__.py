# -*- coding: utf-8 -*-
"""强化学习模块 - Reinforcement Learning

统一强化学习框架，支持:
  - 策略梯度算法: PPO, A2C, DQN, Q-Learning, Policy Gradient
  - 内在动机奖励: 好奇心, 授权量, 计数基, 信息增益
  - 分层强化学习: 选项框架, 子目标发现
  - 经验回放: 优先回放, N-Step, 离线数据集, 蓄水池采样
"""

from .unified_rl import UnifiedRLSystem, UnifiedRLConfig

from .algorithms.agents import QLearningAgent, DQNAgent, PolicyGradientAgent
from .buffer import (
    ReplayBuffer, PrioritizedReplayBuffer, NStepBuffer,
    OfflineDataset, ReservoirBuffer, Experience,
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
import logging
_logger = logging.getLogger(__name__)


def get_rl_system(config=None):
    """获取强化学习系统实例"""
    return UnifiedRLSystem(config)


__all__ = [
    'UnifiedRLSystem', 'UnifiedRLConfig', 'get_rl_system',
    'QLearningAgent', 'DQNAgent', 'PolicyGradientAgent',
    'ReplayBuffer', 'PrioritizedReplayBuffer', 'NStepBuffer',
    'OfflineDataset', 'ReservoirBuffer', 'Experience',
    'PPOAgent', 'A2CAgent', 'ActorCriticNetwork', 'PPOConfig', 'RolloutBuffer',
    'IntrinsicRewardSystem', 'IntrinsicRewardConfig',
    'InverseDynamicsModel', 'ForwardDynamicsModel',
    'CountBasedExploration', 'EmpowermentEstimator', 'InformationGainEstimator',
    'OptionController', 'SubgoalDiscovery', 'Subgoal', 'Option',
]


try:
    from common.L3_0_base.base.singleton.singleton import LazyModuleLoader

    def __getattr__(name):
        return LazyModuleLoader.submodule_getattr(__name__, name)
except ImportError as e:
    _logger.debug("__init__ 执行失败: %s", e)
