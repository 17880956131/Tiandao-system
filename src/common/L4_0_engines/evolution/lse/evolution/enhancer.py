from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L2_0_tools.path.canon import path_canon

import json
import logging
import os
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

from ._types import (
    MutationType,
    DeltaRecord,
    MCTSNodeTypes as MCTSNode
) # [修复 2026-08-17 代码内部死引用专项] 真实符号为 MCTSNodeTypes
import numpy as np

_logger = logging.getLogger("LSEEnhancer")

_DATA_DIR: Optional[str] = None

def _get_data_dir() -> str:
    global _DATA_DIR
    if _DATA_DIR is None:
        _DATA_DIR = str(path_canon.get_data_dir("lse"))
        os.makedirs(_DATA_DIR, exist_ok=True)
    return _DATA_DIR

def __getattr__(name: str):
    if name == "DATA_DIR":
        return _get_data_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class DeltaGatedFitness(BaseModule):
    def __init__(self, delta_threshold: float = 0.001, history_size: int = 200):
        self._delta_threshold = delta_threshold
        self._parent_fitness: Optional[float] = None
        self._parent_generation: int = 0
        self._delta_history: deque = deque(maxlen=history_size)
        self._total_accepts = 0
        self._total_rejects = 0

    def set_parent(self, fitness: float, generation: int = 0):
        self._parent_fitness = fitness
        self._parent_generation = generation

    def evaluate(self, child_fitness: float) -> Tuple[float, bool]:
        if self._parent_fitness is None:
            self._parent_fitness = child_fitness
            self._delta_history.append(0.0)
            self._total_accepts += 1
            return child_fitness, True

        delta = child_fitness - self._parent_fitness
        self._delta_history.append(delta)

        if delta > self._delta_threshold:
            self._parent_fitness = child_fitness
            self._parent_generation += 1
            self._total_accepts += 1
            return child_fitness, True

        self._total_rejects += 1
        return self._parent_fitness, False

    def should_update_ema(self) -> bool:
        if len(self._delta_history) < 3:
            return True
        recent = list(self._delta_history)[-3:]
        return sum(r > self._delta_threshold for r in recent) >= 1

    @property
    def acceptance_rate(self) -> float:
        total = self._total_accepts + self._total_rejects
        return self._total_accepts / total if total else 0.0

    @property
    def mean_delta(self) -> float:
        return float(np.mean(list(self._delta_history))) if self._delta_history else 0.0

    def get_stats(self) -> Dict[str, Any]:
        return {
            "parent_fitness": self._parent_fitness,
            "parent_generation": self._parent_generation,
            "delta_threshold": self._delta_threshold,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "mean_delta": round(self.mean_delta, 6),
            "total_accepts": self._total_accepts,
            "total_rejects": self._total_rejects,
        }


class TreeGuidedMutator(BaseModule):
    def __init__(self, n_rollouts: int = 5, c_puct: float = 2.0, history_size: int = 500):
        self._n_rollouts = n_rollouts
        self._c_puct = c_puct
        self._root = MCTSNode(MutationType.NONE)
        self._history: List[DeltaRecord] = deque(maxlen=history_size)
        self._mutation_types = [m for m in MutationType if m != MutationType.NONE]

    def search(self, context_features: np.ndarray,
               evaluate_fn: Callable[[MutationType], float]) -> MutationType:
        self._root.parent = MCTSNode(MutationType.NONE)
        self._root.visits = 1
        self._root.total_delta = 0.0
        self._root.avg_delta = 0.0
        self._root.children = [
            MCTSNode(mt, parent=self._root) for mt in self._mutation_types
        ]

        warm_children = self._warm_start(context_features)
        for mt, delta in warm_children:
            for child in self._root.children:
                if child.mutation_type == mt:
                    child.visits = 1
                    child.total_delta = delta
                    child.avg_delta = delta
                    self._root.visits += 1
                    self._root.total_delta += delta
                    break

        for _ in range(self._n_rollouts):
            node = self._select(self._root)
            if node.mutation_type == MutationType.NONE:
                continue

            delta = evaluate_fn(node.mutation_type)
            self._backpropagate(node, delta)

        best_child = max(
            self._root.children,
            key=lambda c: c.avg_delta if c.visits > 0 else -float("inf"),
        )
        self._root.visits += 1
        self._root.total_delta += best_child.avg_delta
        self._root.avg_delta = self._root.total_delta / self._root.visits

        return best_child.mutation_type

    def record_outcome(self, mutation_type: MutationType, context: np.ndarray,
                       delta: float, parent_fitness: float, child_fitness: float,
                       accepted: bool):
        self._history.append(DeltaRecord(
            mutation_type=mutation_type,
            context_features=context.copy(),
            delta=delta,
            parent_fitness=parent_fitness,
            child_fitness=child_fitness,
            accepted=accepted,
        ))

    def _warm_start(self, context: np.ndarray) -> List[Tuple[MutationType, float]]:
        if len(self._history) < 5 or context is None:
            return []
        hist_arr = np.array([r.context_features for r in self._history])
        if hist_arr.ndim < 2 or len(context) < 2:
            return []
        context_2d = context.reshape(1, -1)
        similarities = np.dot(context_2d, hist_arr.T).flatten()
        similarities = similarities / (np.linalg.norm(context) * np.linalg.norm(
            hist_arr, axis=1) + 1e-8)

        type_scores: Dict[MutationType, List[float]] = {}
        for sim, record in zip(similarities, self._history):
            if sim > 0.5:
                type_scores.setdefault(record.mutation_type, []).append(record.delta * sim)

        return [
            (mt, float(np.mean(deltas)))
            for mt, deltas in sorted(
                type_scores.items(), key=lambda x: -np.mean(x[1])
            )[:3]
        ]

    def _select(self, node: MCTSNode) -> MCTSNode:
        while node.children:
            if any(c.visits == 0 for c in node.children):
                return [c for c in node.children if c.visits == 0][0]
            node = max(node.children, key=lambda c: c.ucb_score)
        return node

    @staticmethod
    def _backpropagate(node: MCTSNode, delta: float):
        while node is not None:
            node.visits += 1
            node.total_delta += delta
            node.avg_delta = node.total_delta / node.visits
            node = node.parent

    def get_stats(self) -> Dict[str, Any]:
        return {
            "n_rollouts": self._n_rollouts,
            "history_size": len(self._history),
            "root_visits": self._root.visits,
            "root_avg_delta": round(self._root.avg_delta, 6),
            "children": [
                {"type": c.mutation_type.value, "visits": c.visits,
                 "avg_delta": round(c.avg_delta, 6)}
                for c in sorted(
                    self._root.children, key=lambda x: -x.visits,
                )[:5]
            ],
        }

    def save_history(self):
        path = os.path.join(_get_data_dir(), "mcts_history.json")
        data = [
            {
                "type": r.mutation_type.value,
                "delta": r.delta,
                "parent_fitness": r.parent_fitness,
                "child_fitness": r.child_fitness,
                "accepted": r.accepted,
                "ts": r.timestamp,
            }
            for r in list(self._history)[-500:]
        ]
        with open(path, "w") as f:
            json.dump(data, f)
        _logger.info("[LSE-MCTS] 历史已保存: %d 条", len(data))

    def load_history(self) -> bool:
        path = os.path.join(_get_data_dir(), "mcts_history.json")
        if not os.path.exists(path):
            return False
        with open(path, "r") as f:
            data = json.load(f)
        for d in data:
            self._history.append(DeltaRecord(
                mutation_type=MutationType(d["type"]),
                context_features=np.zeros(10, dtype=np.float32),
                delta=d["delta"],
                parent_fitness=d["parent_fitness"],
                child_fitness=d["child_fitness"],
                accepted=d["accepted"],
                timestamp=d.get("ts", time.time()),
            ))
        _logger.info("[LSE-MCTS] 历史已加载: %d 条", len(self._history))
        return True


class MetaEvolutionPredictor(BaseModule):
    def __init__(self, context_dim: int = 10, n_mutation_types: int = 10):
        self._context_dim = context_dim
        self._n_types = n_mutation_types
        rng = np.random.default_rng(42)
        self._W = rng.normal(0, 0.01, (context_dim, n_mutation_types)).astype(np.float32)
        self._b = np.zeros(n_mutation_types, dtype=np.float32)
        self._lr = 0.01
        self._n_updates = 0

    def predict(self, context: np.ndarray) -> Dict[MutationType, float]:
        if context is None or len(context) < self._context_dim:
            return {}
        ctx = np.asarray(context[:self._context_dim], dtype=np.float32)
        scores = np.dot(ctx, self._W) + self._b
        mutation_types = [m for m in MutationType if m != MutationType.NONE]
        return {
            mt: float(scores[i])
            for i, mt in enumerate(mutation_types)
            if i < self._n_types
        }

    def recommend(self, context: np.ndarray, top_k: int = 3) -> List[Tuple[MutationType, float]]:
        preds = self.predict(context)
        if not preds:
            return [(MutationType.ADJUST_LR, 0.5), (MutationType.WIDEN, 0.3)]
        sorted_preds = sorted(preds.items(), key=lambda x: -x[1])
        return sorted_preds[:top_k]

    def update(self, context: np.ndarray, mutation_type: MutationType, delta: float):
        if context is None or len(context) < self._context_dim:
            return
        ctx = np.asarray(context[:self._context_dim], dtype=np.float32)
        mt_idx = list(m for m in MutationType if m != MutationType.NONE).index(mutation_type)
        pred = float(np.dot(ctx, self._W[:, mt_idx]) + self._b[mt_idx])
        error = delta - pred
        self._W[:, mt_idx] += self._lr * error * ctx
        self._b[mt_idx] += self._lr * error
        self._n_updates += 1
        if self._n_updates % 50 == 0:
            self._lr = max(0.001, self._lr * 0.9)

    def save(self):
        path = os.path.join(_get_data_dir(), "meta_predictor.npz")
        np.savez(path, W=self._W, b=self._b, n_updates=self._n_updates, lr=self._lr)
        _logger.info("[LSE-Meta] 预测器已保存: %d updates", self._n_updates)

    def load(self) -> bool:
        path = os.path.join(_get_data_dir(), "meta_predictor.npz")
        if not os.path.isfile(path):
            return False
        data = np.load(path)
        self._W = data["W"]
        self._b = data["b"]
        self._n_updates = int(data.get("n_updates", 0))
        self._lr = float(data.get("lr", 0.01))
        _logger.info("[LSE-Meta] 预测器已加载: %d updates", self._n_updates)
        return True

    def get_stats(self) -> Dict[str, Any]:
        return {
            "context_dim": self._context_dim,
            "n_types": self._n_types,
            "n_updates": self._n_updates,
            "lr": round(self._lr, 6),
            "W_norm": round(float(np.linalg.norm(self._W)), 4),
        }


class DeltaGatedEMA(BaseModule):
    def __init__(self, alpha: float = 0.9, delta_threshold: float = 0.001):
        self._alpha = alpha
        self._delta_threshold = delta_threshold
        self._delta_gate = DeltaGatedFitness(delta_threshold=delta_threshold)
        self._applied_count = 0
        self._rejected_count = 0

    def merge(self, old_weights: np.ndarray, new_weights: np.ndarray,
              old_performance: float, new_performance: float) -> Tuple[np.ndarray, bool]:
        if old_weights.shape != new_weights.shape:
            _logger.debug("[LSE-EMA] 形状不匹配: %s vs %s", old_weights.shape, new_weights.shape)
            return old_weights, False

        self._delta_gate.set_parent(old_performance)
        _, accepted = self._delta_gate.evaluate(new_performance)

        if accepted:
            merged = self._alpha * old_weights + (1.0 - self._alpha) * new_weights
            self._applied_count += 1
            return merged.astype(old_weights.dtype), True
        else:
            self._rejected_count += 1
            return old_weights, False

    @property
    def acceptance_rate(self) -> float:
        total = self._applied_count + self._rejected_count
        return self._applied_count / total if total else 0.0

    def get_stats(self) -> Dict[str, Any]:
        return {
            "alpha": self._alpha,
            "delta_threshold": self._delta_threshold,
            "applied": self._applied_count,
            "rejected": self._rejected_count,
            "acceptance_rate": round(self.acceptance_rate, 4),
        }


class LSEEvolutionEnhancer(BaseModule):
    def __init__(self, delta_threshold: float = 0.001, n_rollouts: int = 5,
                 context_dim: int = 10):
        self._delta_fitness = DeltaGatedFitness(delta_threshold=delta_threshold)
        self._tree_mutator = TreeGuidedMutator(n_rollouts=n_rollouts)
        self._meta_predictor = MetaEvolutionPredictor(context_dim=context_dim)
        self._ema_gate = DeltaGatedEMA(delta_threshold=delta_threshold)
        self._context_cache: Dict[str, float] = {}
        self._current_context: Optional[np.ndarray] = None

        self._tree_mutator.load_history()
        self._meta_predictor.load()

    def update_context(self, metrics: Dict[str, Any]):
        fields = [
            metrics.get("loss", 1.0),
            metrics.get("accuracy", 0.0),
            metrics.get("energy", 0.5),
            metrics.get("entropy", 0.5),
            metrics.get("attention", 0.5),
            metrics.get("gradient_norm", 0.5),
            metrics.get("stagnation", 0.0),
            metrics.get("convergence_gap", 1.0),
            metrics.get("safety_violations", 0.0),
            metrics.get("model_size_mb", 1.0),
        ]
        self._current_context = np.array(fields, dtype=np.float32)
        self._context_cache.update(metrics)

    def evaluate_delta(self, child_fitness: float) -> Tuple[float, bool]:
        return self._delta_fitness.evaluate(child_fitness)

    def recommend_mutation(self) -> Tuple[MutationType, float]:
        context = (
            self._current_context
            if self._current_context is not None
            else np.zeros(10, dtype=np.float32)
        )

        meta_recs = self._meta_predictor.recommend(context, top_k=3)

        def evaluation_fn(mt: MutationType) -> float:
            for rec_mt, score in meta_recs:
                if rec_mt == mt:
                    return score
            return 0.0

        best_mt = self._tree_mutator.search(context, evaluation_fn)
        best_score = max(
            (score for mt, score in meta_recs if mt == best_mt), default=0.0
        )
        return best_mt, best_score

    def record_mutation_outcome(self, mutation_type: MutationType,
                                parent_fitness: float, child_fitness: float,
                                accepted: bool):
        context = (
            self._current_context
            if self._current_context is not None
            else np.zeros(10, dtype=np.float32)
        )
        delta = child_fitness - parent_fitness

        self._tree_mutator.record_outcome(
            mutation_type, context, delta, parent_fitness, child_fitness, accepted,
        )
        self._meta_predictor.update(context, mutation_type, delta)

    def gated_ema(self, old_weights: np.ndarray, new_weights: np.ndarray,
                  old_perf: float, new_perf: float) -> Tuple[np.ndarray, bool]:
        return self._ema_gate.merge(old_weights, new_weights, old_perf, new_perf)

    def set_parent_fitness(self, fitness: float):
        self._delta_fitness.set_parent(fitness)

    @property
    def context(self) -> Dict[str, float]:
        return dict(self._context_cache)

    def save(self):
        self._tree_mutator.save_history()
        self._meta_predictor.save()
        _logger.info("[LSE] 全量状态已保存")

    def get_stats(self) -> Dict[str, Any]:
        return {
            "delta_fitness": self._delta_fitness.get_stats(),
            "tree_search": self._tree_mutator.get_stats(),
            "meta_predictor": self._meta_predictor.get_stats(),
            "ema_gate": self._ema_gate.get_stats(),
            "context": self._context_cache,
        }


_enhancer: Optional[LSEEvolutionEnhancer] = None


def get_lse_enhancer(delta_threshold: float = 0.001,
                     n_rollouts: int = 5) -> LSEEvolutionEnhancer:
    global _enhancer
    if _enhancer is None:
        _enhancer = LSEEvolutionEnhancer(
            delta_threshold=delta_threshold, n_rollouts=n_rollouts,
        )
    return _enhancer
