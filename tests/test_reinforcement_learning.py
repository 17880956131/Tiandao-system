# -*- coding: utf-8 -*-
"""强化学习模块核心功能测试"""

import sys
import os
import numpy as np
import pytest

_src = os.path.join(os.path.dirname(__file__), '..', 'src')
if _src not in sys.path:
    sys.path.insert(0, _src)


def test_actor_critic_forward():
    from tiandao.engines.modeling.models.reinforcement_learning.policy_optimization import (
        ActorCriticNetwork,
    )
    state_dim, action_dim = 16, 4
    net = ActorCriticNetwork(state_dim, action_dim, hidden_dim=32)
    state = np.random.randn(state_dim).astype(np.float32)
    probs, value, h_shared = net.forward(state)
    assert probs.shape == (action_dim,)
    assert np.allclose(np.sum(probs), 1.0, atol=1e-5)
    assert isinstance(value, float)
    assert h_shared.shape == (32,)


def test_ppo_get_action():
    from tiandao.engines.modeling.models.reinforcement_learning.policy_optimization import (
        PPOAgent, PPOConfig,
    )
    state_dim, action_dim = 8, 3
    config = PPOConfig(lr=1e-3, gamma=0.99)
    agent = PPOAgent(state_dim, action_dim, config=config)
    state = np.random.randn(state_dim).astype(np.float32)
    action = agent.get_action(state)
    assert 0 <= action < action_dim


def test_ppo_store_and_update():
    from tiandao.engines.modeling.models.reinforcement_learning.policy_optimization import (
        PPOAgent, PPOConfig,
    )
    state_dim, action_dim = 8, 3
    config = PPOConfig(lr=1e-3, n_epochs=1, batch_size=4)
    agent = PPOAgent(state_dim, action_dim, config=config)
    for _ in range(8):
        state = np.random.randn(state_dim).astype(np.float32)
        action, log_prob, value = agent.step(state)
        reward = float(np.random.randn())
        agent.store_transition(state, action, reward, log_prob, value, done=False)
    metrics = agent.update(last_value=0.0)
    assert 'policy_loss' in metrics


def test_a2c_agent():
    from tiandao.engines.modeling.models.reinforcement_learning.a2c_agent import A2CAgent
    state_dim, action_dim = 8, 3
    agent = A2CAgent(state_dim, action_dim)
    state = np.random.randn(state_dim).astype(np.float32)
    action = agent.get_action(state)
    assert 0 <= action < action_dim
    next_state = np.random.randn(state_dim).astype(np.float32)
    info = agent.update(state, action, reward=1.0,
                        next_state=next_state, done=False)
    assert 'policy_loss' in info


def test_hierarchical_rl():
    from tiandao.engines.modeling.models.reinforcement_learning.hierarchical_rl import (
        OptionController, SubgoalDiscovery,
    )
    state_dim, action_dim = 8, 3
    controller = OptionController(state_dim, action_dim, n_options=2)
    assert controller is not None
    state = np.random.randn(state_dim).astype(np.float32)
    opt = controller.select_option(state)
    assert 0 <= opt < 2
    subgoal_disc = SubgoalDiscovery(state_dim, n_subgoals=3)
    assert subgoal_disc is not None
