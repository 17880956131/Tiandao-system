#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内在动机驱动系统
为AI系统提供好奇心和内在驱动力,实现主动探索和学习
"""

import numpy as np
import logging
import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from enum import Enum

from common.L3_0_base import BaseModule


class MotivationType(Enum):
    """动机类型"""
    CURIOSITY = "curiosity"
    COMPETENCE = "competence"
    AUTONOMY = "autonomy"
    RELATEDNESS = "relatedness"
    UNCERTAINTY = "uncertainty"
    NOVELTY = "novelty"


from common.L1_0_definitions.types.cognitive.curiosity_types import CuriosityState


@dataclass
class ExplorationGoal:
    """探索目标"""
    goal_id: str
    motivation_type: MotivationType
    target_concept: str
    expected_info_gain: float
    priority: float
    created_at: float = field(default_factory=time.time)
    attempts: int = 0
    success: bool = False


class IntrinsicMotivationSystem(BaseModule):
    """内在动机驱动系统 - 为系统提供主动探索的内在驱动力"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name='IntrinsicMotivationSystem', config=config)
        self.config = config or {}

        self.state_dim = self.config.get('state_dim', 128)
        self.novelty_threshold = self.config.get('novelty_threshold', 0.3)
        self.uncertainty_threshold = self.config.get(
            'uncertainty_threshold', 0.5)

        self.curiosity_state = CuriosityState()
        self.exploration_goals: List[ExplorationGoal] = []
        self.knowledge_gaps: Dict[str, float] = {}

        self.intrinsic_reward_history: List[float] = []
        self.max_history = 1000

        self.motivation_weights = {
            MotivationType.CURIOSITY: 0.4,
            MotivationType.COMPETENCE: 0.2,
            MotivationType.AUTONOMY: 0.15,
            MotivationType.NOVELTY: 0.15,
            MotivationType.UNCERTAINTY: 0.1
        }

        self.logger.info("内在动机系统初始化完成")

    def calculate_intrinsic_reward(
        self,
        observation: np.ndarray,
        prediction: np.ndarray,
        actual: np.ndarray
    ) -> float:
        """计算内在奖励"""
        prediction_error = float(np.mean(np.abs(prediction - actual)))

        self.curiosity_state.prediction_error = prediction_error
        self.curiosity_state.surprise_level = min(1.0, prediction_error * 2)

        novelty = self._calculate_novelty(observation)
        self.curiosity_state.novelty_score = novelty

        learning_progress = self._calculate_learning_progress()
        self.curiosity_state.learning_progress = learning_progress

        self.curiosity_state.exploration_bonus = (
            self.curiosity_state.surprise_level * 0.5 +
            novelty * 0.3 +
            learning_progress * 0.2
        )

        intrinsic_reward = (
            self.curiosity_state.surprise_level * self.motivation_weights[MotivationType.CURIOSITY] +
            novelty * self.motivation_weights[MotivationType.NOVELTY] +
            learning_progress *
            self.motivation_weights[MotivationType.COMPETENCE]
        )

        self.intrinsic_reward_history.append(intrinsic_reward)
        if len(self.intrinsic_reward_history) > self.max_history:
            self.intrinsic_reward_history.pop(0)

        return intrinsic_reward

    def _calculate_novelty(self, observation: np.ndarray) -> float:
        """计算新颖性分数"""
        if not hasattr(self, '_observation_buffer'):
            self._observation_buffer = []
            self._buffer_size = 100

        self._observation_buffer.append(observation.copy())
        if len(self._observation_buffer) > self._buffer_size:
            self._observation_buffer.pop(0)

        if len(self._observation_buffer) < 2:
            return 0.5

        buffer_array = np.array(self._observation_buffer[:-1])
        current = observation

        distances = np.linalg.norm(buffer_array - current, axis=1)
        avg_distance = np.mean(distances)
        max_distance = np.max(distances) if len(distances) > 0 else 1.0

        novelty = min(1.0, avg_distance / (max_distance + 1e-6))
        return novelty

    def _calculate_learning_progress(self) -> float:
        """计算学习进步"""
        if len(self.intrinsic_reward_history) < 10:
            return 0.5

        recent = self.intrinsic_reward_history[-20:]
        older = self.intrinsic_reward_history[-40:-20] if len(
            self.intrinsic_reward_history) >= 40 else recent

        if len(older) == 0:
            return 0.5

        recent_mean = np.mean(recent)
        older_mean = np.mean(older)

        progress = recent_mean - older_mean
        progress = (progress + 1.0) / 2.0
        return max(0.0, min(1.0, progress))

    def generate_exploration_goal(
        self,
        knowledge_state: Dict[str, Any],
        environment_hint: Optional[str] = None
    ) -> Optional[ExplorationGoal]:
        """生成探索目标"""
        self._update_knowledge_gaps(knowledge_state)

        if not self.knowledge_gaps:
            return None

        max_gap_concept = max(self.knowledge_gaps.items(), key=lambda x: x[1])
        target_concept = max_gap_concept[0]

        if self._recent_goal_exists(target_concept):
            return None

        goal = ExplorationGoal(
            goal_id=f"explore_{target_concept}_{int(time.time() * 1000)}",
            motivation_type=MotivationType.CURIOSITY,
            target_concept=target_concept,
            expected_info_gain=self.knowledge_gaps[target_concept],
            priority=self.knowledge_gaps[target_concept]
        )

        self.exploration_goals.append(goal)
        self.exploration_goals = self.exploration_goals[-50:]

        return goal

    def _update_knowledge_gaps(self, knowledge_state: Dict[str, Any]):
        """更新知识缺口"""
        concepts = knowledge_state.get('concepts', [])
        confidence_scores = knowledge_state.get('confidences', {})

        for concept in concepts:
            confidence = confidence_scores.get(concept, 0.5)
            gap = 1.0 - confidence

            if concept in self.knowledge_gaps:
                self.knowledge_gaps[concept] = (
                    self.knowledge_gaps[concept] * 0.7 + gap * 0.3
                )
            else:
                self.knowledge_gaps[concept] = gap

        max_gaps = 20
        if len(self.knowledge_gaps) > max_gaps:
            sorted_gaps = sorted(
                self.knowledge_gaps.items(),
                key=lambda x: x[1],
                reverse=True
            )
            self.knowledge_gaps = dict(sorted_gaps[:max_gaps])

    def _recent_goal_exists(self, target_concept: str) -> bool:
        """检查最近是否存在相同目标"""
        recent_goals = self.exploration_goals[-5:]
        return any(
            g.target_concept == target_concept and
            time.time() - g.created_at < 300
            for g in recent_goals
        )

    def select_action_based_on_motivation(
        self,
        available_actions: List[Dict[str, Any]],
        current_state: np.ndarray,
        world_model_predictions: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict[str, Any]:
        """基于动机选择动作"""
        if not available_actions:
            return {}

        action_scores = []

        for action in available_actions:
            score = self._evaluate_action(
                action, current_state, world_model_predictions)
            action_scores.append((action, score))

        action_scores.sort(key=lambda x: x[1], reverse=True)

        best_action = action_scores[0][0] if action_scores else {}

        return {
            'selected_action': best_action,
            'motivation_score': action_scores[0][1] if action_scores else 0.0,
            'all_scores': [(a['name'], s) for a, s in action_scores[:5]],
            'curiosity_state': {
                'surprise': self.curiosity_state.surprise_level,
                'novelty': self.curiosity_state.novelty_score,
                'progress': self.curiosity_state.learning_progress
            }
        }

    def _evaluate_action(
        self,
        action: Dict[str, Any],
        state: np.ndarray,
        predictions: Optional[Dict[str, np.ndarray]]
    ) -> float:
        """评估动作的动机分数"""
        base_score = action.get('expected_reward', 0.5)

        curiosity_bonus = self.curiosity_state.exploration_bonus * 0.3

        novelty_bonus = 0.0
        if predictions and 'predicted_state' in predictions:
            predicted = predictions['predicted_state']
            novelty = self._calculate_novelty(predicted)
            novelty_bonus = novelty * 0.2

        uncertainty_bonus = 0.0
        if predictions and 'uncertainty' in predictions:
            uncertainty_bonus = predictions['uncertainty'] * 0.15

        total_score = (
            base_score * 0.4 +
            curiosity_bonus +
            novelty_bonus +
            uncertainty_bonus
        )

        return total_score

    def update_after_exploration(
        self,
        goal: ExplorationGoal,
        success: bool,
        info_gain: float
    ):
        """探索后更新"""
        goal.success = success
        goal.attempts += 1

        if goal.target_concept in self.knowledge_gaps:
            if success:
                self.knowledge_gaps[goal.target_concept] *= 0.5
            else:
                self.knowledge_gaps[goal.target_concept] *= 0.9

    def get_curiosity_metrics(self) -> Dict[str, float]:
        """获取好奇心指标"""
        return {
            'surprise_level': self.curiosity_state.surprise_level,
            'novelty_score': self.curiosity_state.novelty_score,
            'learning_progress': self.curiosity_state.learning_progress,
            'exploration_bonus': self.curiosity_state.exploration_bonus,
            'prediction_error': self.curiosity_state.prediction_error,
            'avg_intrinsic_reward': (
                np.mean(self.intrinsic_reward_history[-100:])
                if self.intrinsic_reward_history else 0.0
            ),
            'active_goals': len(self.exploration_goals),
            'known_concepts': len(self.knowledge_gaps)
        }

    def should_explore(self) -> bool:
        """判断是否应该探索"""
        metrics = self.get_curiosity_metrics()

        if metrics['novelty_score'] < self.novelty_threshold:
            return True

        if metrics['learning_progress'] < 0.3:
            return True

        if metrics['surprise_level'] > 0.7:
            return True

        return False

    def get_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        return {
            'curiosity_metrics': self.get_curiosity_metrics(),
            'motivation_weights': {
                k.value: v for k, v in self.motivation_weights.items()
            },
            'top_knowledge_gaps': dict(
                sorted(
                    self.knowledge_gaps.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:5]
            ),
            'should_explore': self.should_explore(),
            'active_exploration_goals': len([
                g for g in self.exploration_goals
                if time.time() - g.created_at < 600
            ])
        }
