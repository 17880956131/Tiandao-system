# -*- coding: utf-8 -*-
"""
马尔可夫状态转移预测器（从L2/L3/L4三套实现中整合的最优版本）

核心算法：一阶马尔可夫链 + Laplace平滑 + 在线更新
"""
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base.base.predictor.base import BaseBranchPredictor


class MarkovStatePredictor(BaseBranchPredictor):
    """基于马尔可夫状态转移的预测器

    整合了三套实现的优点：
    - 来自 L2/btb.py 的矩阵式概率更新（高效）
    - 来自 L3/branch_predictor.py 的统计指标
    - 来自 L4/integration.py 的多样性指标
    """

    def __init__(self, num_states: int = 256):
        super().__init__(name='MarkovStatePredictor')
        self.num_states = num_states
        self.current_state = 0
        self._smoothing = 0.01
        self._state_counts = np.zeros(num_states, dtype=np.int32)
        self._trans_counts = np.zeros((num_states, num_states), dtype=np.int32)
        self._trans_probs = np.ones((num_states, num_states), dtype=np.float32) / num_states

    def predict(self, branch_key: Any = None,
                context: Optional[Dict[str, Any]] = None) -> Tuple[int, float]:
        if isinstance(branch_key, int):
            state = branch_key
        elif context and 'from_state' in context:
            state = context['from_state']
        else:
            state = self.current_state
        if not (0 <= state < self.num_states):
            return 0, 0.0
        probs = self._trans_probs[state]
        top = int(np.argmax(probs))
        conf = float(probs[top])
        return top, conf

    def predict_top_k(self, from_state: int, k: int = 3) -> List[Tuple[int, float]]:
        if not (0 <= from_state < self.num_states):
            return []
        probs = self._trans_probs[from_state]
        indices = np.argsort(probs)[-k:][::-1]
        return [(int(i), float(probs[i])) for i in indices]

    def update(self, branch_key: Any = None, actual_target: Any = None,
               context: Optional[Dict[str, Any]] = None):
        if isinstance(branch_key, int):
            from_state = branch_key
        elif context and 'from_state' in context:
            from_state = context['from_state']
        else:
            from_state = self.current_state
        to_state = actual_target
        if not isinstance(to_state, int):
            return
        if 0 <= from_state < self.num_states and 0 <= to_state < self.num_states:
            predicted, _ = self.predict(from_state)
            self._record_result(predicted == to_state)
            self._trans_counts[from_state, to_state] += 1
            self._recompute_row(from_state)
        self.current_state = to_state
        if 0 <= to_state < self.num_states:
            self._state_counts[to_state] += 1

    def _recompute_row(self, state: int):
        row = self._trans_counts[state]
        row_sum = row.sum() + self.num_states * self._smoothing
        self._trans_probs[state] = (row + self._smoothing) / row_sum

    def get_statistics(self) -> Dict[str, Any]:
        total = int(self._state_counts.sum())
        if total == 0:
            return {'entropy': 0.0, 'most_likely_state': 0, 'state_diversity': 0}
        probs = self._state_counts / total
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        return {
            'entropy': float(entropy),
            'most_likely_state': int(np.argmax(self._state_counts)),
            'state_diversity': int(np.sum(self._state_counts > 0)),
        }

    def reset(self):
        super().reset()
        self.current_state = 0
        self._state_counts.fill(0)
        self._trans_counts.fill(0)
        self._trans_probs.fill(1.0 / self.num_states)
