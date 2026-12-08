from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L3_0_base.base.sparse.attention import BaseSparseAttention

import logging
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SLIDING_WINDOW_SIZE = 64
LOW_RANK_RATIO = 0.25
CACHE_TTL_SECONDS = 30.0
SURROGATE_SAMPLE_MIN = 20
EARLY_STOP_PATIENCE = 5
BATCH_MAX_SIZE = 16
DEGRADE_BATTERY_THRESHOLD = 0.20
DEGRADE_CPU_THRESHOLD = 0.85


class AttentionOptimizer(BaseModule):
    def __init__(self, head_dim: int = 64, hidden_size: int = 256,
                 window_size: int = SLIDING_WINDOW_SIZE,
                 low_rank_ratio: float = LOW_RANK_RATIO,
                 cache_ttl: float = CACHE_TTL_SECONDS):
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.window_size = window_size
        self.low_rank_dim = max(8, int(hidden_size * low_rank_ratio))
        self.cache_ttl = cache_ttl
        self._query_cache: Dict[str, Tuple[np.ndarray, float]] = {}
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._stats: Dict[str, Any] = {"sparse_applied": 0, "low_rank_applied": 0,
                                         "cache_hits": 0, "cache_misses": 0,
                                         "total_queries": 0}

    def sparse_attention_mask(self, seq_len: int) -> np.ndarray:
        """生成滑动窗口掩码（委托 BaseSparseAttention）"""
        mask = BaseSparseAttention.make_sliding_window_mask(
            seq_len, self.window_size, backend="numpy"
        )
        mask[0, :self.window_size] = 1.0
        mask[-1, -self.window_size:] = 1.0
        self._stats["sparse_applied"] += 1
        return mask

    def low_rank_project(self, Q: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        d = self.low_rank_dim
        n, hd = Q.shape
        if n <= d:
            return Q, K
        proj_Q = np.random.randn(hd, d).astype(np.float32) / np.sqrt(hd)
        proj_K = np.random.randn(hd, d).astype(np.float32) / np.sqrt(hd)
        Q_low = Q @ proj_Q
        K_low = K @ proj_K
        self._stats["low_rank_applied"] += 1
        return Q_low, K_low

    def compute_low_rank_attention(self, Q: np.ndarray, K: np.ndarray,
                                    V: np.ndarray) -> np.ndarray:
        Q_low, K_low = self.low_rank_project(Q, K)
        V_low = V @ np.random.randn(V.shape[1], self.low_rank_dim).astype(np.float32) / np.sqrt(V.shape[1])
        scores = Q_low @ K_low.T / np.sqrt(self.low_rank_dim)
        attention = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        attention = attention / (attention.sum(axis=-1, keepdims=True) + 1e-8)
        return attention @ V_low

    def cache_query(self, query_hash: str, attention_output: np.ndarray) -> None:
        self._query_cache[query_hash] = (attention_output.copy(), time.time())
        self._prune_cache()

    def lookup_cache(self, query_hash: str) -> Optional[np.ndarray]:
        self._stats["total_queries"] += 1
        if query_hash in self._query_cache:
            cached, ts = self._query_cache[query_hash]
            if time.time() - ts < self.cache_ttl:
                self._cache_hits += 1
                self._stats["cache_hits"] += 1
                return cached
            del self._query_cache[query_hash]
        self._cache_misses += 1
        self._stats["cache_misses"] += 1
        return None

    def _prune_cache(self) -> None:
        now = time.time()
        expired = [k for k, (_, ts) in self._query_cache.items()
                    if now - ts > self.cache_ttl]
        for k in expired:
            del self._query_cache[k]

    def hash_input(self, x: np.ndarray) -> str:
        sample = x.flatten()[:64].astype(np.float32)
        return "q_" + hex(hash(sample.tobytes()))[-16:]

    def get_stats(self) -> Dict[str, Any]:
        total = max(1, self._stats["total_queries"])
        return {
            "sparse_applied": self._stats["sparse_applied"],
            "low_rank_applied": self._stats["low_rank_applied"],
            "cache_hit_rate": round(self._stats["cache_hits"] / total, 3),
            "cache_size": len(self._query_cache),
            "low_rank_dim": self.low_rank_dim,
            "window_size": self.window_size,
        }


class GeneticAlgorithmAccelerator(BaseModule):
    def __init__(self, surrogate_sample_min: int = SURROGATE_SAMPLE_MIN,
                 early_stop_patience: int = EARLY_STOP_PATIENCE):
        self.surrogate_sample_min = surrogate_sample_min
        self.early_stop_patience = early_stop_patience
        self._surrogate_X: List[np.ndarray] = []
        self._surrogate_y: List[float] = []
        self._surrogate_coeff: Optional[np.ndarray] = None
        self._fitness_history: Dict[str, List[float]] = {}
        self._parent_weights: Dict[str, np.ndarray] = {}
        self._stats: Dict[str, Any] = {"surrogate_predictions": 0,
                                         "real_evaluations": 0,
                                         "early_stops": 0,
                                         "weight_inherited": 0}

    def train_surrogate(self, features: List[np.ndarray],
                         fitnesses: List[float]) -> bool:
        if len(features) < self.surrogate_sample_min:
            return False
        X = np.array([f.flatten()[:128] for f in features], dtype=np.float32)
        y = np.array(fitnesses, dtype=np.float32)
        try:
            self._surrogate_coeff = np.linalg.lstsq(
                np.c_[X, np.ones(len(X))], y, rcond=None)[0]
            self._surrogate_X = features[-50:]
            self._surrogate_y = fitnesses[-50:]
            return True
        except np.linalg.LinAlgError as e:
            logger.warning("train_surrogate 执行失败: %s", e)
            return False

    def predict_fitness(self, features: np.ndarray) -> Optional[float]:
        if self._surrogate_coeff is None:
            return None
        flat = features.flatten()[:128]
        X_aug = np.append(flat, 1.0).astype(np.float32)
        self._stats["surrogate_predictions"] += 1
        return float(np.dot(X_aug, self._surrogate_coeff))

    def check_early_stop(self, model_id: str, fitness: float) -> bool:
        self._stats["real_evaluations"] += 1
        if model_id not in self._fitness_history:
            self._fitness_history[model_id] = []
        history = self._fitness_history[model_id]
        history.append(fitness)
        if len(history) > self.early_stop_patience:
            recent = history[-self.early_stop_patience:]
            if all(recent[i] >= recent[i + 1] for i in range(len(recent) - 1)):
                self._stats["early_stops"] += 1
                return True
        return False

    def inherit_weights(self, parent_id: str, child_id: str,
                         child_weights: np.ndarray,
                         mutation_mask: Optional[np.ndarray] = None) -> np.ndarray:
        if parent_id in self._parent_weights:
            parent = self._parent_weights[parent_id]
            if parent.shape == child_weights.shape:
                inherited = parent.copy()
                if mutation_mask is not None:
                    inherited[mutation_mask] = child_weights[mutation_mask]
                self._stats["weight_inherited"] += 1
                return inherited
        self._parent_weights[child_id] = child_weights
        return child_weights

    def store_parent(self, model_id: str, weights: np.ndarray) -> None:
        self._parent_weights[model_id] = weights.copy()

    def get_stats(self) -> Dict[str, Any]:
        total_eval = max(1, self._stats["real_evaluations"])
        return {
            "surrogate_ratio": round(
                self._stats["surrogate_predictions"] /
                (self._stats["surrogate_predictions"] + total_eval), 3),
            "early_stop_rate": round(self._stats["early_stops"] / total_eval, 3),
            "weight_inherited": self._stats["weight_inherited"],
            "surrogate_trained": self._surrogate_coeff is not None,
        }


class PipelineParallelizer(BaseModule):
    def __init__(self, max_batch_size: int = BATCH_MAX_SIZE,
                 battery_threshold: float = DEGRADE_BATTERY_THRESHOLD,
                 cpu_threshold: float = DEGRADE_CPU_THRESHOLD):
        self.max_batch_size = max_batch_size
        self.battery_threshold = battery_threshold
        self.cpu_threshold = cpu_threshold
        self._batch_queue: deque = deque(maxlen=max_batch_size * 4)
        self._stage_queues: Dict[str, deque] = {}
        self._stage_threads: Dict[str, threading.Thread] = {}
        self._results: Dict[str, Any] = {}
        self._idle_tasks: deque = deque(maxlen=100)
        self._degradation_level: int = 0
        self._lock = threading.RLock()
        self._stats: Dict[str, Any] = {"batches_processed": 0,
                                         "async_tasks_completed": 0,
                                         "degradations": 0}

    def register_stage(self, name: str, handler: Callable) -> None:
        self._stage_queues[name] = deque(maxlen=256)
        self._results[name] = None
        self._stage_threads[name] = threading.Thread(
            target=self._stage_worker, args=(name, handler), daemon=True)
        self._stage_threads[name].start()

    def _stage_worker(self, name: str, handler: Callable) -> None:
        q = self._stage_queues[name]
        while True:
            try:
                if q:
                    item = q.popleft()
                    self._results[name] = handler(item)
                else:
                    time.sleep(0.01)
            except Exception as e:
                logger.error("stage %s failed: %s", name, e)

    def push_stage(self, name: str, data: Any) -> None:
        if name in self._stage_queues:
            self._stage_queues[name].append(data)

    def accumulate_batch(self, item: Any) -> Optional[List[Any]]:
        self._batch_queue.append(item)
        if len(self._batch_queue) >= self.max_batch_size:
            batch = list(self._batch_queue)
            self._batch_queue.clear()
            self._stats["batches_processed"] += 1
            return batch
        return None

    def drain_batch(self) -> Optional[List[Any]]:
        if self._batch_queue:
            batch = list(self._batch_queue)
            self._batch_queue.clear()
            self._stats["batches_processed"] += 1
            return batch
        return None

    def schedule_async(self, task: Callable, args: tuple = ()) -> None:
        self._idle_tasks.append((task, args))

    def run_idle_tasks(self, max_count: int = 3) -> int:
        completed = 0
        for _ in range(min(max_count, len(self._idle_tasks))):
            if self._idle_tasks:
                task, args = self._idle_tasks.popleft()
                try:
                    task(*args)
                    completed += 1
                    self._stats["async_tasks_completed"] += 1
                except Exception as e:
                    logger.error("idle task failed: %s", e)
        return completed

    def check_degradation(self, battery: float = 1.0, cpu_load: float = 0.5) -> int:
        new_level = 0
        if battery < self.battery_threshold:
            new_level = max(new_level, 2)
        if cpu_load > self.cpu_threshold:
            new_level = max(new_level, 1)
        if new_level != self._degradation_level:
            self._degradation_level = new_level
            self._stats["degradations"] += 1
        return self._degradation_level

    def get_degradation_mode(self) -> str:
        if self._degradation_level == 0:
            return "full"
        elif self._degradation_level == 1:
            return "reduced_cognitive"
        return "minimal"

    def should_skip_expensive(self) -> bool:
        return self._degradation_level >= 2

    def should_skip_moderate(self) -> bool:
        return self._degradation_level >= 1

    def get_stats(self) -> Dict[str, Any]:
        return {
            "batches_processed": self._stats["batches_processed"],
            "async_completed": self._stats["async_tasks_completed"],
            "degradation_level": self._degradation_level,
            "degradation_mode": self.get_degradation_mode(),
            "batch_queue_size": len(self._batch_queue),
            "idle_queue_size": len(self._idle_tasks),
        }

    def shutdown(self) -> None:
        with self._lock:
            self._batch_queue.clear()
            self._idle_tasks.clear()
            for q in self._stage_queues.values():
                q.clear()
