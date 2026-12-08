# -*- coding: utf-8 -*-
"""
学习系统基类

提炼自 STDPLearning、RealTimeLearningSystem 等学习类的共同模式。

所有学习系统（强化学习、监督学习、无监督学习、元学习等）都应继承自此基类，
通过统一的接口实现动态组合和插件式替换。
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..module.module import BaseModule


@dataclass
class BaseExperience:
    """经验数据基类

    所有学习算法的经验数据都应继承自此结构，
    保证回放缓冲、学习器之间的兼容性。
    """
    state: Any
    action: Any
    reward: float
    next_state: Any
    done: bool = False
    timestamp: float = 0.0


class BaseLearningSystem(BaseModule):
    """学习系统基类 — 统一学习算法接口

    提供学习系统的标准生命周期方法：
    - learn(): 从经验中学习
    - predict(): 根据当前状态预测动作
    - update(): 更新学习参数（学习率等）
    - save()/load(): 持久化学习状态

    子类只需实现 _learn()、_predict() 等核心方法，
    上层模块通过统一接口调用，实现学习算法的动态替换。
    """

    def __init__(self, name: str = 'BaseLearningSystem'):
        super().__init__(name=name)
        self.learning_rate: float = 0.01
        self.total_steps: int = 0
        self.total_episodes: int = 0
        self.total_reward: float = 0.0

    @abstractmethod
    def _learn(self, experience: BaseExperience) -> None:
        """从单条经验中学习 — 子类必须实现

        Args:
            experience: 学习经验数据
        """
        ...

    @abstractmethod
    def _predict(self, state: Any) -> Any:
        """根据状态预测动作/输出 — 子类必须实现

        Args:
            state: 当前状态

        Returns:
            预测的动作或输出
        """
        ...

    def learn(self, experience: BaseExperience) -> None:
        """从经验中学习（带统计）

        Args:
            experience: 学习经验数据
        """
        self._learn(experience)
        self.total_steps += 1
        self.total_reward += experience.reward
        if experience.done:
            self.total_episodes += 1

    def predict(self, state: Any) -> Any:
        """根据状态预测动作/输出

        Args:
            state: 当前状态

        Returns:
            预测的动作或输出
        """
        return self._predict(state)

    def update_learning_rate(self, new_lr: float) -> None:
        """更新学习率

        Args:
            new_lr: 新的学习率
        """
        self.learning_rate = max(0.0, new_lr)

    def get_stats(self) -> Dict[str, Any]:
        """获取学习统计信息

        Returns:
            学习统计字典
        """
        avg_reward = self.total_reward / max(1, self.total_episodes)
        return {
            'learning_rate': self.learning_rate,
            'total_steps': self.total_steps,
            'total_episodes': self.total_episodes,
            'total_reward': self.total_reward,
            'avg_reward': avg_reward,
        }

    @abstractmethod
    def _save_state(self) -> Dict[str, Any]:
        """保存学习状态 — 子类必须实现

        Returns:
            状态字典
        """
        ...

    @abstractmethod
    def _load_state(self, state: Dict[str, Any]) -> None:
        """加载学习状态 — 子类必须实现

        Args:
            state: 状态字典
        """
        ...

    def save(self, path: str) -> None:
        """保存学习状态到文件

        Args:
            path: 保存路径
        """
        import pickle
        state = self._save_state()
        state['_meta'] = {
            'learning_rate': self.learning_rate,
            'total_steps': self.total_steps,
            'total_episodes': self.total_episodes,
            'total_reward': self.total_reward,
            'class_name': self.__class__.__name__,
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)

    def load(self, path: str) -> None:
        """从文件加载学习状态

        Args:
            path: 加载路径
        """
        import os
        import pickle
        if not os.path.exists(path):
            return
        with open(path, 'rb') as f:
            state = pickle.load(f)
        meta = state.pop('_meta', {})
        self.learning_rate = meta.get('learning_rate', 0.01)
        self.total_steps = meta.get('total_steps', 0)
        self.total_episodes = meta.get('total_episodes', 0)
        self.total_reward = meta.get('total_reward', 0.0)
        self._load_state(state)


class BaseReplayBuffer(BaseModule):
    """经验回放缓冲基类

    所有回放缓冲（FIFO、优先级、分层等）都应继承自此基类，
    保证与学习系统的兼容性。
    """

    def __init__(self, capacity: int = 10000, name: str = 'BaseReplayBuffer'):
        super().__init__(name=name)
        self.capacity = capacity
        self._buffer: List[BaseExperience] = []

    def add(self, experience: BaseExperience) -> None:
        """添加一条经验

        Args:
            experience: 学习经验
        """
        if len(self._buffer) >= self.capacity:
            self._buffer.pop(0)
        self._buffer.append(experience)

    def sample(self, batch_size: int) -> List[BaseExperience]:
        """随机采样一批经验

        Args:
            batch_size: 批次大小

        Returns:
            经验列表
        """
        import random
        if len(self._buffer) < batch_size:
            return list(self._buffer)
        return random.sample(self._buffer, batch_size)

    def __len__(self) -> int:
        return len(self._buffer)

    def clear(self) -> None:
        """清空缓冲"""
        self._buffer.clear()


class BaseMetaLearner(BaseModule):
    """元学习器基类 — 学会如何学习

    负责动态调整学习策略（学习率、探索率等），
    所有元学习算法都应继承自此基类。
    """

    def __init__(self, name: str = 'BaseMetaLearner'):
        super().__init__(name=name)
        self.history: List[float] = []
        self.max_history: int = 100

    def update(self, performance: float) -> Dict[str, float]:
        """根据最新表现更新学习策略

        Args:
            performance: 当前表现指标（越高越好）

        Returns:
            更新后的学习参数字典
        """
        self.history.append(performance)
        if len(self.history) > self.max_history:
            self.history.pop(0)
        return self._compute_adjustment(performance)

    @abstractmethod
    def _compute_adjustment(self, performance: float) -> Dict[str, float]:
        """计算学习参数调整量 — 子类必须实现

        Args:
            performance: 当前表现

        Returns:
            调整后的学习参数字典
        """
        ...

    def get_trend(self, window: int = 20) -> float:
        """获取近期表现趋势

        Args:
            window: 窗口大小

        Returns:
            趋势值（正=上升，负=下降）
        """
        if len(self.history) < window:
            return 0.0
        recent = self.history[-window:]
        return (recent[-1] - recent[0]) / window


__all__ = [
    'BaseExperience',
    'BaseLearningSystem',
    'BaseReplayBuffer',
    'BaseMetaLearner',
]
