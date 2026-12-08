import time
import threading
import logging
from common.L1_0_definitions.brand import get_logger
from collections import defaultdict
from typing import Any, Dict, List, Optional

from common.L3_0_base import BaseModule
logger = get_logger("data_storagecollect.learner")


class LearningScheduler(BaseModule):
    def __init__(self, min_samples: int = 50, cooldown_sec: float = 60.0):
        self._min_samples = min_samples
        self._cooldown_sec = cooldown_sec
        self._last_learn_time = 0.0
        self._lock = threading.Lock()
        self._aggregator: Dict[str, defaultdict] = {}
        self._total_samples = 0
        self._learn_count = 0
        self._enabled = True
        self._on_learn: Optional[Any] = None
        logger.info("LearningScheduler initialized (min_samples=%d, cooldown=%ss)", min_samples, cooldown_sec)

    def set_learn_callback(self, callback) -> None:
        self._on_learn = callback

    def ingest(self, batch: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not self._enabled:
            return None
        aggregated = self._aggregate(batch)
        with self._lock:
            self._total_samples += len(batch)
        should_learn = self._should_trigger_learning()
        if should_learn:
            return self._prepare_learn_data(aggregated)
        return None

    def _aggregate(self, batch: List[Dict]) -> Dict[str, Any]:
        by_action = defaultdict(int)
        by_target = defaultdict(int)
        by_type = defaultdict(int)
        total = len(batch)
        for entry in batch:
            by_action[entry.get("action", "unknown")] += 1
            target = entry.get("target", "")
            if target:
                by_target[target] += 1
            action = entry.get("action", "")
            if action in ("click", "task_complete"):
                by_type["interaction"] += 1
            elif action in ("scroll", "input"):
                by_type["browse"] += 1
            elif action == "feedback":
                by_type["feedback"] += 1
            else:
                by_type["other"] += 1
        return {
            "total": total,
            "action_distribution": dict(by_action),
            "target_ranking": sorted(by_target.items(), key=lambda x: x[1], reverse=True)[:10],
            "behavior_type": dict(by_type),
        }

    def _should_trigger_learning(self) -> bool:
        with self._lock:
            if self._total_samples < self._min_samples:
                return False
            now = time.time()
            if now - self._last_learn_time < self._cooldown_sec:
                return False
            return True

    def _prepare_learn_data(self, aggregated: Dict) -> Dict[str, Any]:
        with self._lock:
            self._last_learn_time = time.time()
            self._learn_count += 1
            total = self._total_samples
            self._total_samples = 0
        data = {
            "aggregated": aggregated,
            "total_samples_since_last": total,
            "learn_iteration": self._learn_count,
            "timestamp": int(time.time() * 1000),
        }
        if self._on_learn:
            try:
                self._on_learn(data)
            except Exception as e:
                logger.warning("_prepare_learn_data 执行失败: %s", e)
                logger.exception("learn callback error")
        logger.info("triggered learning #%d (samples=%d)", self._learn_count, total)
        return data

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_samples_in_buffer": self._total_samples,
                "learn_count": self._learn_count,
                "last_learn_time": self._last_learn_time,
                "enabled": self._enabled,
                "min_samples": self._min_samples,
                "cooldown_sec": self._cooldown_sec,
            }

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        logger.info("LearningScheduler %s", "enabled" if enabled else "disabled")

    def force_learn(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._total_samples < 1:
                return None
            total = self._total_samples
            self._total_samples = 0
            self._last_learn_time = time.time()
            self._learn_count += 1
        data = {
            "total_samples_since_last": total,
            "learn_iteration": self._learn_count,
            "timestamp": int(time.time() * 1000),
            "forced": True,
        }
        logger.info("forced learning #%d", self._learn_count)
        return data
