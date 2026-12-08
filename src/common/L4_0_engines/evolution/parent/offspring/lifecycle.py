from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.evolution.lifecycle_types import (
    ParentState, OffspringState,
)
import logging
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class ParentOffspringLifecycle(BaseModule):
    def __init__(self):
        self.parent_state = ParentState.HEALTHY
        self._parent_since = time.time()
        self._state_history: List[Dict[str, Any]] = []

        self._offspring_states: Dict[str, OffspringState] = {}
        self._offspring_results: Dict[str, Dict[str, Any]] = {}
        self._offspring_count = 0

        self._crash_recovery_count = 0
        self._emergency_reproduction_count = 0
        self._last_crash_time: Optional[float] = None

        self._health_threshold_suboptimal = 0.5
        self._health_threshold_crashed = 0.1
        self._error_rate_threshold_suboptimal = 0.05
        self._error_rate_threshold_crashed = 0.3

        self._callbacks: Dict[str, List[Callable]] = {
            'on_parent_healthy': [],
            'on_parent_suboptimal': [],
            'on_parent_crashed': [],
            'on_parent_recovered': [],
            'on_offspring_testing': [],
            'on_offspring_passed': [],
            'on_offspring_crashed': [],
            'on_atomic_switch': [],
            'on_emergency_reproduction': [],
        }

    def on(self, event: str, callback: Callable) -> None:
        if event in self._callbacks:
            self._callbacks[event].append(callback)

    def _emit(self, event: str, **kwargs) -> None:
        for cb in self._callbacks.get(event, []):
            try:
                cb(**kwargs)
            except Exception as e:
                logger.debug("callback %s error: %s", event, e)

    def assess_parent_from_health(self, health: float, error_rate: float,
                                    survival_mode: bool) -> ParentState:
        previous = self.parent_state

        if survival_mode or error_rate > self._error_rate_threshold_crashed:
            new_state = ParentState.CRASHED
        elif health < self._health_threshold_crashed:
            new_state = ParentState.CRASHED
        elif health < self._health_threshold_suboptimal or error_rate > self._error_rate_threshold_suboptimal:
            new_state = ParentState.SUBOPTIMAL
        else:
            new_state = ParentState.HEALTHY

        if new_state != previous:
            self.parent_state = new_state
            ts = time.time()
            self._state_history.append({
                'from': previous.value, 'to': new_state.value,
                'time': ts, 'health': health, 'error_rate': error_rate,
            })

            if new_state == ParentState.CRASHED:
                self._last_crash_time = ts
                self._crash_recovery_count += 1
                logger.error("parent CRASHED: health=%.3f err=%.3f survival=%s",
                             health, error_rate, survival_mode)
                self._emit('on_parent_crashed', health=health,
                           error_rate=error_rate)
            elif new_state == ParentState.SUBOPTIMAL:
                logger.warning("parent SUBOPTIMAL: health=%.3f err=%.3f",
                               health, error_rate)
                self._emit('on_parent_suboptimal', health=health,
                           error_rate=error_rate)
            elif new_state == ParentState.HEALTHY and previous == ParentState.CRASHED:
                logger.info("parent recovered: health=%.3f", health)
                self._emit('on_parent_recovered', health=health)
            elif new_state == ParentState.HEALTHY:
                self._emit('on_parent_healthy', health=health)

        return self.parent_state

    def start_offspring(self, offspring_id: str,
                        metadata: Optional[Dict[str, Any]] = None) -> None:
        self._offspring_count += 1
        self._offspring_states[offspring_id] = OffspringState.TESTING
        self._offspring_results[offspring_id] = {
            'started_at': time.time(),
            'metadata': metadata or {},
        }
        logger.info("offspring '%s' started TESTING", offspring_id)
        self._emit('on_offspring_testing', offspring_id=offspring_id)

    def offspring_passed(self, offspring_id: str,
                         fitness: float, metadata: Optional[Dict] = None) -> bool:
        if offspring_id not in self._offspring_states:
            return False

        self._offspring_states[offspring_id] = OffspringState.PASSED
        rec = self._offspring_results[offspring_id]
        rec['finished_at'] = time.time()
        rec['fitness'] = fitness
        if metadata:
            rec.update(metadata)

        logger.info("offspring '%s' PASSED: fitness=%.4f", offspring_id, fitness)
        self._emit('on_offspring_passed', offspring_id=offspring_id,
                    fitness=fitness)
        return True

    def offspring_crashed(self, offspring_id: str,
                          reason: str = "") -> None:
        if offspring_id not in self._offspring_states:
            return

        self._offspring_states[offspring_id] = OffspringState.CRASHED
        rec = self._offspring_results[offspring_id]
        rec['finished_at'] = time.time()
        rec['crash_reason'] = reason

        logger.warning("offspring '%s' CRASHED: %s", offspring_id, reason)
        self._emit('on_offspring_crashed', offspring_id=offspring_id,
                    reason=reason)

    def trigger_atomic_switch(self, offspring_id: str,
                               new_model_data: Dict[str, Any]) -> bool:
        if offspring_id not in self._offspring_states:
            return False
        if self._offspring_states[offspring_id] != OffspringState.PASSED:
            return False

        logger.info("atomic switch: parent→offspring '%s'", offspring_id)

        self._state_history.append({
            'from': self.parent_state.value,
            'to': ParentState.HEALTHY.value,
            'time': time.time(),
            'reason': 'atomic_switch',
            'offspring_id': offspring_id,
        })
        self.parent_state = ParentState.HEALTHY

        self._emit('on_atomic_switch', offspring_id=offspring_id,
                    model_data=new_model_data)
        return True

    def trigger_emergency_reproduction(self, dna_snapshot: Optional[Dict] = None
                                        ) -> Dict[str, Any]:
        self._emergency_reproduction_count += 1
        logger.critical("emergency reproduction triggered (count=%d)",
                         self._emergency_reproduction_count)

        self._state_history.append({
            'from': self.parent_state.value,
            'to': ParentState.SUBOPTIMAL.value,
            'time': time.time(),
            'reason': 'emergency_reproduction',
        })
        self.parent_state = ParentState.SUBOPTIMAL

        self._emit('on_emergency_reproduction',
                    emergency_count=self._emergency_reproduction_count,
                    dna_snapshot=dna_snapshot)

        return {
            'emergency_count': self._emergency_reproduction_count,
            'has_dna_snapshot': dna_snapshot is not None,
            'state': self.parent_state.value,
        }

    def get_lifecycle_summary(self) -> Dict[str, Any]:
        return {
            'parent_state': self.parent_state.value,
            'parent_uptime': time.time() - self._parent_since,
            'crash_count': self._crash_recovery_count,
            'emergency_reproduction_count': self._emergency_reproduction_count,
            'last_crash_time': self._last_crash_time,
            'offspring_total': self._offspring_count,
            'offspring_states': {
                oid: st.value for oid, st in self._offspring_states.items()
            },
            'offspring_by_state': {
                'testing': sum(1 for s in self._offspring_states.values()
                               if s == OffspringState.TESTING),
                'passed': sum(1 for s in self._offspring_states.values()
                              if s == OffspringState.PASSED),
                'crashed': sum(1 for s in self._offspring_states.values()
                               if s == OffspringState.CRASHED),
            },
            'state_history_count': len(self._state_history),
            'recent_transitions': self._state_history[-5:],
        }

    def get_crash_recovery_strategy(self) -> Dict[str, Any]:
        passed = [oid for oid, st in self._offspring_states.items()
                  if st == OffspringState.PASSED]
        [oid for oid, st in self._offspring_states.items()
                   if st == OffspringState.TESTING]

        if passed:
            return {
                'strategy': 'activate_last_known_good',
                'candidate': passed[-1],
                'available_passed': len(passed),
            }

        if self._emergency_reproduction_count > 0:
            return {
                'strategy': 'emergency_reproduction_retry',
                'retry_count': self._emergency_reproduction_count,
            }

        return {
            'strategy': 'emergency_reproduction',
            'note': 'no known good offspring, must reproduce from scratch',
        }
