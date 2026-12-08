"""
instance.py
认知服务实例
每个用户独立
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from common.L4_0_engines.cognitive.security.matrix import IsolatedServiceMatrix

_l = logging.getLogger(__name__)


class CognitiveInstance(BaseModule):
    """
    认知服务实例
    每个用户独立
    """

    def __init__(self, user_id: str, storage: "IsolatedServiceMatrix"):
        self.user_id = user_id
        self.storage = storage

        self.user_state = storage.load_user_data(user_id, 'cognitive_state') or {
            'weights': {},
            'knowledge': {},
            'experience_count': 0,
            'last_active': time.time()
        }

        self.cache = {}

        print(f"🧠 认知实例启动 | 用户: {user_id[:8]}... | "
              f"经验: {self.user_state['experience_count']}")

    def process(self, input_data):
        """
        处理用户请求
        使用用户专属数据
        """
        result = self._inference(input_data)

        reward = self._compute_reward(result)
        self._learn(input_data, result, reward)

        self.storage.add_experience(self.user_id, input_data, result, reward)

        self.user_state['experience_count'] += 1
        self.user_state['last_active'] = time.time()
        self.storage.save_user_data(self.user_id, 'cognitive_state', self.user_state)

        return {
            'user_id': self.user_id[:8],
            'result': result,
            'confidence': result.get('confidence', 0.5),
            'experience': self.user_state['experience_count']
        }

    def _inference(self, input_data):
        """本地推理"""
        concept = input_data.get('concept', 'unknown')

        knowledge = self.storage.load_user_data(self.user_id, f"knowledge_{concept}")

        return {
            'concept': concept,
            'confidence': 0.7 if knowledge else 0.3,
            'knowledge': knowledge
        }

    def _compute_reward(self, result):
        """计算奖励"""
        return result.get('confidence', 0.5)

    def _learn(self, input_data, result, reward):
        """本地学习"""
        if reward > 0.7:
            concept = input_data.get('concept')
            if concept:
                self.storage.save_knowledge(
                    self.user_id,
                    concept,
                    result.get('knowledge', {}),
                    reward
                )


__all__ = ['CognitiveInstance']
