from __future__ import annotations
from common.L3_0_base import BaseModule
import copy
import logging
import threading
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class HotSwapRegistry(BaseModule):
    def __init__(self):
        self._rwlock = threading.RLock()
        self._active_model: Optional[Dict[str, Any]] = None
        self._active_id: Optional[str] = None
        self._previous: Optional[Dict[str, Any]] = None
        self._swap_count = 0
        self._swap_history: list = []
        self._min_improvement = 0.01
        self._last_swap_time = 0.0

    def register(self, model_id: str, model_data: Dict[str, Any]) -> bool:
        with self._rwlock:
            if self._active_model is None:
                self._active_model = copy.deepcopy(model_data)
                self._active_id = model_id
                self._swap_count += 1
                self._swap_history.append({
                    'id': model_id, 'time': time.time(),
                    'reason': 'initial_register',
                    'fitness': model_data.get('fitness', 0),
                })
                logger.info("hotswap: initial model registered [%s]", model_id)
                return True

            current_fitness = self._active_model.get('fitness', 0)
            candidate_fitness = model_data.get('fitness', 0)

            if candidate_fitness <= current_fitness + self._min_improvement:
                logger.debug("hotswap: candidate [%s] fitness=%.4f <= current %.4f, skipping",
                             model_id, candidate_fitness, current_fitness)
                return False

            self._previous = copy.deepcopy(self._active_model)
            self._active_model = copy.deepcopy(model_data)
            self._active_id = model_id
            self._swap_count += 1
            self._last_swap_time = time.time()
            self._swap_history.append({
                'id': model_id, 'time': self._last_swap_time,
                'reason': 'fitness_upgrade',
                'fitness': candidate_fitness,
                'previous_fitness': current_fitness,
            })
            logger.info("hotswap: [%s] fitness %.4f → %.4f (swap #%d)",
                        model_id, current_fitness, candidate_fitness,
                        self._swap_count)
            return True

    def get_active(self) -> Optional[Dict[str, Any]]:
        with self._rwlock:
            if self._active_model is None:
                return None
            return copy.deepcopy(self._active_model)

    def get_active_id(self) -> Optional[str]:
        with self._rwlock:
            return self._active_id

    def rollback(self) -> bool:
        with self._rwlock:
            if self._previous is None:
                return False
            self._active_model = copy.deepcopy(self._previous)
            self._active_id = self._previous.get('id', 'rollback')
            self._previous = None
            self._swap_history.append({
                'id': 'rollback', 'time': time.time(),
                'reason': 'manual_rollback',
            })
            logger.warning("hotswap: rolled back to previous model")
            return True

    def get_swap_history(self, limit: int = 10) -> list:
        with self._rwlock:
            return self._swap_history[-limit:]

    @property
    def swap_count(self) -> int:
        return self._swap_count
