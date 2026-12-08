import time
import os
import pickle
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from common.L3_0_base import (
    BaseModule,
    BaseExperience,
    BaseLearningSystem,
    BaseReplayBuffer,
    BaseMetaLearner,
)


from common.L1_0_definitions.types.reinforcement.experience_types import Experience


class STDPLearning(BaseLearningSystem):
    """
    脉冲时序依赖可塑性（STDP）学习器
    专门为SNN优化的实时学习算法

    继承自 BaseLearningSystem，复用统一的学习接口和统计方法
    """

    def __init__(self, input_size=512, output_size=5):
        super().__init__(name='STDPLearning')
        self.input_size = input_size
        self.output_size = output_size
        self.learning_rate = 0.01

        self.weights = np.random.uniform(0, 0.1, (output_size, input_size)).astype(np.float32)

        self.pre_trace = np.zeros(input_size, dtype=np.float32)
        self.post_trace = np.zeros(output_size, dtype=np.float32)

        self.tau_pre = 20.0
        self.tau_post = 20.0
        self.A_plus = 0.1
        self.A_minus = 0.12

        self.buffer = deque(maxlen=10000)

    def _learn(self, experience: BaseExperience) -> None:
        """从单条经验中学习（基类接口实现）"""
        exp = experience
        self.buffer.append(exp)

        pre_spike = (exp.state > 0.5).astype(np.float32)

        post_spike = np.zeros(self.output_size, dtype=np.float32)
        if exp.reward > 0:
            post_spike[exp.action] = exp.reward

        self.stdp_update(pre_spike, post_spike)

    def _predict(self, state) -> np.ndarray:
        """根据状态预测动作分数（基类接口实现）"""
        pre_spike = (state > 0.5).astype(np.float32)
        return self.weights @ pre_spike

    def stdp_update(self, pre_spike, post_spike, dt=1.0):
        """STDP权重更新 - fire together, wire together"""
        self.pre_trace = self.pre_trace * np.exp(-dt/self.tau_pre) + pre_spike
        self.post_trace = self.post_trace * np.exp(-dt/self.tau_post) + post_spike

        delta_w = np.zeros_like(self.weights)

        for i in range(self.output_size):
            if post_spike[i] > 0:
                delta_w[i, :] = self.A_plus * self.pre_trace
            else:
                for j in range(self.input_size):
                    if pre_spike[j] > 0:
                        delta_w[i, j] = -self.A_minus * self.post_trace[i]

        self.weights += self.learning_rate * delta_w
        self.weights = np.clip(self.weights, 0.0, 0.5)

    def hebbian_update(self, pre_spike, post_spike):
        """Hebbian学习：简单的共现增强"""
        delta_w = self.learning_rate * np.outer(post_spike, pre_spike)
        self.weights += delta_w
        self.weights = np.clip(self.weights, 0.0, 0.5)

    def learn_from_experience(self, exp: Experience):
        """从单个经验中在线学习（兼容旧接口）"""
        self.learn(exp)

    def replay_learning(self, batch_size=32):
        """经验回放：从记忆中批量学习"""
        if len(self.buffer) < batch_size:
            return

        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        for idx in indices:
            self._learn(self.buffer[idx])
            self.total_steps += 1

    def get_stats(self):
        """获取学习统计信息（扩展基类统计）"""
        base_stats = super().get_stats()
        base_stats.update({
            'buffer_size': len(self.buffer),
            'weight_mean': float(np.mean(self.weights)),
            'weight_std': float(np.std(self.weights)),
        })
        return base_stats

    def _save_state(self) -> dict:
        """保存学习状态（基类接口实现）"""
        return {
            'weights': self.weights,
            'pre_trace': self.pre_trace,
            'post_trace': self.post_trace,
        }

    def _load_state(self, state: dict) -> None:
        """加载学习状态（基类接口实现）"""
        self.weights = state['weights']
        self.pre_trace = state['pre_trace']
        self.post_trace = state['post_trace']

    def save(self, path="snn_learning_weights.pkl"):
        """保存学习到的权重（兼容旧接口）"""
        super().save(path)

    def load(self, path="snn_learning_weights.pkl"):
        """加载已学习的权重（兼容旧接口）"""
        super().load(path)


class MetaLearningController(BaseMetaLearner):
    """
    元学习控制器：动态调整学习策略
    让系统学会"如何学习"

    继承自 BaseMetaLearner，复用统一的元学习接口
    """

    def __init__(self):
        super().__init__(name='MetaLearningController')
        self.learning_rate_history = deque(maxlen=100)

    def _compute_adjustment(self, performance: float) -> dict:
        """计算学习参数调整量（基类接口实现）"""
        if len(self.history) < 10:
            return {'learning_rate': 0.01}

        recent = self.history[-10:]
        trend = (recent[-1] - recent[0]) / len(recent)

        if trend > 0:
            new_lr = 0.01 * (1 - 0.1 * min(trend, 1.0))
        else:
            new_lr = 0.01 * (1 + 0.5 * min(abs(trend), 1.0))

        new_lr = float(np.clip(new_lr, 0.005, 0.05))
        self.learning_rate_history.append(new_lr)
        return {'learning_rate': new_lr}

    def adjust_learning_rate(self, current_performance):
        """根据表现动态调整学习率（兼容旧接口）"""
        result = self.update(current_performance)
        return result.get('learning_rate', 0.01)

    def decide_learning_mode(self, avg_reward):
        """决定学习模式：探索 vs 利用"""
        if avg_reward > 0.8:
            return "exploit", 0.1
        elif avg_reward > 0.5:
            return "balanced", 0.25
        else:
            return "explore", 0.5


class ExperienceReplayBuffer(BaseReplayBuffer):
    """SNN 训练用的强化学习经验回放缓冲

    语义与认知记忆系统（common.L3_0_base.memory_system.BaseMemorySystem）不同：
      - 本类存 Experience（强化学习经验元组），用 deque 实现
      - 方法 store_working / consolidate_to_episodic / get_high_reward_experiences 是 RL 概念
      - 不应继承 BaseMemorySystem（违反规则 I：模型-系统分离，禁止概念放大）

    继承自 BaseReplayBuffer，复用统一的缓冲接口

    多层次结构：
      - 工作记忆（短期，deque maxlen=1000）
      - 情景记忆（长期，deque maxlen=10000）
      - 程序记忆（技能，dict）
    """

    def __init__(self):
        super().__init__(capacity=10000, name='ExperienceReplayBuffer')
        self.working_memory = deque(maxlen=1000)
        self.episodic_memory = deque(maxlen=10000)
        self.procedural_memory = {}

    def store_working(self, exp: Experience):
        """存储到工作记忆"""
        self.working_memory.append(exp)
        self.add(exp)

    def consolidate_to_episodic(self, reward_threshold=0.8):
        """记忆巩固：从工作记忆提取高奖励经验到情景记忆"""
        if len(self.working_memory) < 100:
            return 0

        count = 0
        for exp in self.working_memory:
            if exp.reward > reward_threshold:
                self.episodic_memory.append(exp)
                count += 1

        recent = list(self.working_memory)[-50:]
        self.working_memory.clear()
        self.working_memory.extend(recent)

        return count

    def get_high_reward_experiences(self, min_reward=0.7, limit=100):
        """获取高奖励经验用于回放学习"""
        all_exp = list(self.episodic_memory) + list(self.working_memory)
        high_reward = [e for e in all_exp if e.reward >= min_reward]
        return high_reward[:limit]


MemorySystem = ExperienceReplayBuffer


class RealTimeLearningSystem:
    """
    完整的实时学习系统
    整合：STDP学习 + 元学习 + 多层次记忆
    专为SNN+VLA混合架构设计

    使用组合模式而非继承：组合 STDPLearning（学习器） + MetaLearningController（元学习器）
    + ExperienceReplayBuffer（缓冲），实现完整的学习闭环
    """

    def __init__(self, input_size=512, output_size=5):
        super().__init__(name='RealTimeLearningSystem')
        self.stdp_learner = STDPLearning(input_size, output_size)
        self.meta_controller = MetaLearningController()
        self.memory = MemorySystem()

        self.current_state: Optional[np.ndarray] = None
        self.last_action = 0
        self.last_reward = 0.0

        self.learning_frequency = 0.1
        self.replay_frequency = 1.0

        self.last_learn_time = time.time()
        self.last_replay_time = time.time()
        self.last_consolidate_time = time.time()

    def get_reward(self, action: int, result: dict) -> float:
        """从动作结果计算奖励信号"""
        reward = 0.0

        if result.get('task_completed', False):
            reward += 1.0

        progress = result.get('progress', 0.0)
        if progress > 0:
            reward += float(progress) * 0.5

        if result.get('inefficient', False):
            reward -= 0.1

        return float(np.clip(reward, -1.0, 1.0))

    def select_action(self, visual_features: np.ndarray) -> int:
        """根据当前状态选择动作"""
        self.current_state = visual_features.astype(np.float32)

        pre_spike = (visual_features > 0.5).astype(np.float32)

        action_scores = self.stdp_learner.weights @ pre_spike

        stats = self.stdp_learner.get_stats()
        learning_mode, explore_rate = self.meta_controller.decide_learning_mode(
            stats['avg_reward']
        )

        if learning_mode == "explore" and np.random.random() < explore_rate:
            action = int(np.random.randint(0, self.stdp_learner.output_size))
        else:
            action = int(np.argmax(action_scores))

        self.last_action = action
        return action

    def process_feedback(self, action: int, result: dict) -> dict:
        """处理环境反馈，触发完整学习流程"""
        reward = self.get_reward(action, result)
        self.last_reward = reward

        next_state = result.get('next_state', self.current_state)
        if next_state is None:
            next_state = self.current_state

        exp = Experience(
            state=self.current_state,
            action=action,
            reward=reward,
            next_state=next_state.astype(np.float32) if next_state is not None else self.current_state,
            done=result.get('done', False),
            timestamp=time.time()
        )

        self.memory.store_working(exp)

        self.stdp_learner.learn_from_experience(exp)

        new_lr = self.meta_controller.adjust_learning_rate(reward)
        self.stdp_learner.learning_rate = new_lr

        current_time = time.time()
        if current_time - self.last_replay_time > self.replay_frequency:
            self.stdp_learner.replay_learning(batch_size=16)
            self.last_replay_time = current_time

        if current_time - self.last_consolidate_time > 5.0:
            self.memory.consolidate_to_episodic()
            self.last_consolidate_time = current_time

        stats = self.stdp_learner.get_stats()
        return {
            'reward': reward,
            'avg_reward': stats['avg_reward'],
            'learning_rate': new_lr,
            'buffer_size': stats['buffer_size'],
            'episodic_memory_size': len(self.memory.episodic_memory)
        }

    def get_status(self) -> dict:
        """获取系统完整状态"""
        stats = self.stdp_learner.get_stats()
        mode, explore_rate = self.meta_controller.decide_learning_mode(stats['avg_reward'])

        return {
            **stats,
            'learning_mode': mode,
            'explore_rate': explore_rate,
            'working_memory_size': len(self.memory.working_memory),
            'episodic_memory_size': len(self.memory.episodic_memory),
            'current_lr': self.stdp_learner.learning_rate
        }

    def save(self, path="real_time_learning.pkl"):
        """保存整个学习系统状态"""
        state = {
            'stdp_weights': self.stdp_learner.weights,
            'stdp_pre_trace': self.stdp_learner.pre_trace,
            'stdp_post_trace': self.stdp_learner.post_trace,
            'stdp_lr': self.stdp_learner.learning_rate,
            'stdp_total_reward': self.stdp_learner.total_reward,
            'stdp_episode_count': self.stdp_learner.total_episodes,
            'performance_history': list(self.meta_controller.history),
            'working_memory': list(self.memory.working_memory),
            'episodic_memory': list(self.memory.episodic_memory)
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)

    def load(self, path="real_time_learning.pkl"):
        """加载学习系统状态"""
        if os.path.exists(path):
            with open(path, 'rb') as f:
                state = pickle.load(f)
                self.stdp_learner.weights = state['stdp_weights']
                self.stdp_learner.pre_trace = state['stdp_pre_trace']
                self.stdp_learner.post_trace = state['stdp_post_trace']
                self.stdp_learner.learning_rate = state.get('stdp_lr', 0.01)
                self.stdp_learner.total_reward = state.get('stdp_total_reward', 0.0)
                self.stdp_learner.total_episodes = state.get('stdp_episode_count', 0)
                self.meta_controller.history = deque(
                    state.get('performance_history', []), maxlen=100
                )
                for exp in state.get('working_memory', []):
                    self.memory.working_memory.append(exp)
                for exp in state.get('episodic_memory', []):
                    self.memory.episodic_memory.append(exp)
