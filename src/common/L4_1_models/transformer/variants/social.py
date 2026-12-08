import time
import threading
from typing import Any, Dict, List, Tuple
from collections import defaultdict

from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
try:
    import numpy as np
except ImportError as e:
    _logger.debug("social 执行失败: %s", e)
    np = None


class SocialAttention(BaseModule):
    def __init__(self, decay_half_life: float = 300.0, default_salience: float = 0.5):
        self._lock = threading.Lock()
        self.decay_half_life = decay_half_life
        self.default_salience = default_salience

        self.agent_weights: Dict[str, float] = {}
        self._agent_last_seen: Dict[str, float] = {}
        self._feedback_history: List[Tuple[str, str, float]] = []
        self._max_history = 200

        self._task_boost: Dict[str, float] = defaultdict(lambda: 0.0)
        self._base_intent_adjust = 0.0

        self.environment_salience = default_salience

    # ---- 多智能体 ----

    def update_from_agent(self, agent_id: str, signal: float) -> None:
        with self._lock:
            old = self.agent_weights.get(agent_id, 0.0)
            delta = signal - old
            self.agent_weights[agent_id] = old + delta * 0.3
            self._agent_last_seen[agent_id] = time.time()
            self._prune_stale_agents()

    def remove_agent(self, agent_id: str) -> None:
        with self._lock:
            self.agent_weights.pop(agent_id, None)
            self._agent_last_seen.pop(agent_id, None)

    def get_agent_signal(self) -> float:
        with self._lock:
            self._prune_stale_agents()
            if not self.agent_weights:
                return 0.0
            return float(np.tanh(sum(self.agent_weights.values())))

    # ---- 用户反馈 ----

    def update_from_feedback(self, user_action: str, target: str,
                             intensity: float = 1.0) -> None:
        with self._lock:
            self._feedback_history.append((user_action, target, time.time()))
            if len(self._feedback_history) > self._max_history:
                self._feedback_history = self._feedback_history[-self._max_history:]
            if user_action in ("click", "select", "focus", "task_complete"):
                self._task_boost[target] = min(
                    self._task_boost.get(target, 0.0) + 0.05 * intensity, 0.5)
            elif user_action in ("dismiss", "scroll_away", "ignore"):
                self._task_boost[target] = max(
                    self._task_boost.get(target, 0.0) - 0.03 * intensity, 0.0)

    # ---- 环境线索 ----

    def update_environment(self, salience: float) -> None:
        self.environment_salience = max(0.1, min(1.0, salience))

    # ---- 调制输出（直接对接 WeightBalancingConfig） ----

    def get_modulation(self) -> Dict[str, Any]:
        with self._lock:
            agent_signal = self.get_agent_signal()
            self._prune_stale_agents()
            top_tasks = sorted(self._task_boost.items(),
                               key=lambda x: x[1], reverse=True)[:5]
            adjusted_intent = 0.3 + agent_signal * 0.3 + self.environment_salience * 0.2
            adjusted_intent = max(0.1, min(0.7, adjusted_intent))
            return {
                "base_intent_weight": round(adjusted_intent, 4),
                "base_content_weight": round(1.0 - adjusted_intent, 4),
                "min_intent_weight": round(max(0.05, adjusted_intent - 0.2), 4),
                "max_intent_weight": round(min(0.8, adjusted_intent + 0.2), 4),
                "task_type_boost": dict(top_tasks),
            }

    # ---- 查询/调试 ----

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "agent_count": len(self.agent_weights),
                "agent_signal": round(self.get_agent_signal(), 4),
                "environment_salience": self.environment_salience,
                "task_boosts": dict(self._task_boost),
                "feedback_count": len(self._feedback_history),
                "modulation": self.get_modulation(),
            }

    # ---- 内部方法 ----

    def _prune_stale_agents(self) -> None:
        now = time.time()
        stale = [
            aid for aid, ts in self._agent_last_seen.items()
            if now - ts > self.decay_half_life * 3
        ]
        for aid in stale:
            self.agent_weights.pop(aid, None)
            self._agent_last_seen.pop(aid, None)
