# -*- coding: utf-8 -*-
"""认知记忆 - 子模块3"""

import logging
from typing import Dict, Any, List, Optional
from collections import deque
from common.L3_0_base import BaseModule


class CognitiveMemory(BaseModule):
    """认知记忆系统"""

    def __init__(self, max_short_term=100, max_long_term=1000):
        self.logger = logging.getLogger(__name__)
        self.short_term = deque(maxlen=max_short_term)
        self.long_term = deque(maxlen=max_long_term)
        self.associations = {}
        self.logger.info("认知记忆系统初始化完成")

    def add(self, cognitive_state: Dict[str, Any], importance=0.5):
        """添加认知状态到记忆"""
        entry = {
            'state': cognitive_state.copy(),
            'importance': importance,
            'timestamp': len(self.short_term)
        }
        self.short_term.append(entry)
        if importance > 0.7:
            self.long_term.append(entry)
        self._update_associations(entry)

    def _update_associations(self, entry):
        state = entry['state']
        for key, value in state.items():
            if key not in self.associations:
                self.associations[key] = []
            self.associations[key].append({
                'value': value,
                'timestamp': entry['timestamp']
            })
            if len(self.associations[key]) > 100:
                self.associations[key].pop(0)

    def recall(self, query: Optional[Dict] = None,
               n=5) -> List[Dict]:
        if query is None:
            return list(self.short_term)[-n:]
        results = []
        for entry in reversed(self.short_term):
            score = self._match_score(entry['state'], query)
            if score > 0.5:
                results.append({'entry': entry, 'score': score})
        results.sort(key=lambda x: x['score'], reverse=True)
        return [r['entry'] for r in results[:n]]

    def _match_score(self, state, query):
        score = 0.0
        for key, value in query.items():
            if key in state:
                if isinstance(value, (int, float)) and isinstance(state[key], (int, float)):
                    score += 1.0 - abs(value - state[key])
                elif value == state[key]:
                    score += 1.0
        return score / max(len(query), 1)

    def get_associations(self, key: str) -> List[Dict]:
        return self.associations.get(key, [])

    def clear_short_term(self):
        self.short_term.clear()
        self.logger.info("短期记忆已清空")

    def clear_all(self):
        self.short_term.clear()
        self.long_term.clear()
        self.associations.clear()
        self.logger.info("所有记忆已清空")

    def get_stats(self):
        return {
            'short_term_size': len(self.short_term),
            'long_term_size': len(self.long_term),
            'association_keys': list(self.associations.keys())
        }


__all__ = ['CognitiveMemory']
