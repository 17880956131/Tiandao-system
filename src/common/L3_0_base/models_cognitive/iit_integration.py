import json
import logging
import os
import threading
from collections import deque
from itertools import combinations
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

from common.L3_0_base import BaseModule

from ._types import IITPartition, IITState, PartitionSearchMethod
from ._utils import (
    DEFAULT_NODES, GEO_EPSILON, MIP_SEARCH_TIMEOUT,
    PHI_HISTORY_SIZE, STATE_HISTORY_MAX,
    _build_tpm, _causal_strength, _safe_log,
    GNN_CACHE_PATH,
)


class PhiComputer:
    def __init__(self, max_nodes: int = DEFAULT_NODES):
        self.max_nodes = max_nodes
        self._cache: Dict[str, float] = {}
        self._step_count: int = 0

    def compute_phi_geometric(self, state_matrix: np.ndarray) -> float:
        n = min(state_matrix.shape[0], self.max_nodes)
        state = np.asarray(state_matrix, dtype=np.float32)[:n, :n]
        total_mass = float(np.sum(np.abs(state)))
        if total_mass < 1e-8:
            return 0.0
        sv = np.linalg.svd(state, compute_uv=False)
        sv = np.maximum(sv, GEO_EPSILON)
        threshold = max(1e-6, 0.01 * sv[0])
        effective_rank = float(np.sum(sv > threshold))
        sv_norm = sv / (sv.sum() + GEO_EPSILON)
        participation = 1.0 - float(np.sum(sv_norm ** 2))
        rank_ratio = effective_rank / max(1, n)
        diag_strength = float(np.mean(np.abs(np.diag(state))) /
                               max(1e-8, np.mean(np.abs(state))))
        result = 0.5 * rank_ratio + 0.3 * participation + 0.2 * diag_strength
        return float(np.tanh(result))

    def compute_phi_stochastic(self, state_matrix: np.ndarray,
                                pi: Optional[np.ndarray] = None) -> float:
        n = min(state_matrix.shape[0], self.max_nodes)
        state = np.asarray(state_matrix, dtype=np.float32)[:n, :n]
        abs_state = np.abs(state)
        total_mass = float(np.sum(abs_state))
        if total_mass < 1e-8:
            return 0.0
        off_diag = abs_state.copy()
        np.fill_diagonal(off_diag, 0.0)
        total_off = float(np.sum(off_diag))
        total_diag = float(np.sum(np.abs(np.diag(abs_state))))
        coupling_ratio = total_off / max(1e-8, total_off + total_diag)
        row_sums = abs_state.sum(axis=1)
        row_sums = np.maximum(row_sums, GEO_EPSILON)
        cv = float(np.std(row_sums) / np.mean(row_sums)) if np.mean(row_sums) > 0 else 0.0
        return float(np.tanh(0.6 * coupling_ratio + 0.4 * np.tanh(cv)))

    def compute_phi_gaussian(self, state_matrix: np.ndarray) -> float:
        n = min(state_matrix.shape[0], self.max_nodes)
        state = np.asarray(state_matrix, dtype=np.float32)[:n, :n]
        state_vec = state.flatten()
        total_var = float(np.var(state_vec))
        if total_var < GEO_EPSILON:
            return 0.0
        sample_cov = np.abs(state.T @ state) / max(1, n)
        eigvals = np.linalg.eigvalsh(sample_cov)
        eigvals = np.maximum(eigvals, GEO_EPSILON)
        det_log = float(np.sum(np.log(eigvals)))
        trace_log = float(n * _safe_log(float(np.trace(sample_cov)) / max(1, n)))
        phi_g = 0.5 * max(0.0, det_log - trace_log)
        return float(np.tanh(phi_g * 0.5))

    def compute_phi_geometric_mixture(self, state_matrix: np.ndarray,
                                       pi: Optional[np.ndarray] = None) -> float:
        geo = self.compute_phi_geometric(state_matrix)
        stoch = self.compute_phi_stochastic(state_matrix, pi)
        gauss = self.compute_phi_gaussian(state_matrix)
        return float(np.tanh(geo * 0.35 + stoch * 0.35 + gauss * 0.3) * 1.2)

    def compute_phi_all(self, state_matrix: np.ndarray,
                         pi: Optional[np.ndarray] = None) -> Dict[str, float]:
        return {
            "phi_geometric": self.compute_phi_geometric(state_matrix),
            "phi_stochastic": self.compute_phi_stochastic(state_matrix, pi),
            "phi_gaussian": self.compute_phi_gaussian(state_matrix),
            "phi_mixture": self.compute_phi_geometric_mixture(state_matrix, pi),
        }

    def _effective_info(self, connectivity_matrix: np.ndarray) -> float:
        sv = np.linalg.svd(np.asarray(connectivity_matrix), compute_uv=False)
        return float(np.sum(sv) / (np.mean(sv) + 1e-9))

    def compute_standard_phi(self, whole_matrix: np.ndarray,
                              part_matrices: List[np.ndarray]) -> float:
        eff_whole = self._effective_info(whole_matrix)
        eff_parts = sum(self._effective_info(part) for part in part_matrices)
        return max(0.0, eff_whole - eff_parts)


class MIPSearcher:
    def __init__(self, pc: PhiComputer, max_nodes: int = DEFAULT_NODES,
                 method: PartitionSearchMethod = PartitionSearchMethod.HEURISTIC):
        self.pc = pc
        self.max_nodes = max_nodes
        self.method = method
        self._search_count: int = 0
        self._best_partitions: deque = deque(maxlen=20)

    def search(self, state_matrix: np.ndarray) -> IITPartition:
        n = min(state_matrix.shape[0], self.max_nodes)
        state = np.asarray(state_matrix, dtype=np.float32)[:n, :n]

        if self.method == PartitionSearchMethod.HEURISTIC:
            return self._heuristic_search(state)
        elif self.method == PartitionSearchMethod.SPECTRAL:
            return self._spectral_partition(state)
        elif self.method == PartitionSearchMethod.RANDOM_SAMPLING:
            return self._random_search(state)
        else:
            return self._exhaustive_search(state)

    def _heuristic_search(self, state: np.ndarray) -> IITPartition:
        n = state.shape[0]
        phi_min = float('inf')
        best = IITPartition(
            partition_a=[], partition_b=[],
            phi_value=0.0, method=self.method)

        cs = _causal_strength(_build_tpm(state, noise=0.1))
        degrees = np.abs(cs)
        sorted_nodes = np.argsort(-degrees)

        for cut_ratio in [0.2, 0.35, 0.5]:
            cut = max(1, int(n * cut_ratio))
            part_a = sorted_nodes[:cut].tolist()
            part_b = sorted_nodes[cut:].tolist()
            phi_a = self.pc.compute_phi_geometric_mixture(state[np.ix_(part_a, part_a)])
            phi_b = self.pc.compute_phi_geometric_mixture(state[np.ix_(part_b, part_b)])
            phi_cut = min(phi_a, phi_b)
            if phi_cut < phi_min:
                phi_min = phi_cut
                best = IITPartition(
                    partition_a=part_a, partition_b=part_b,
                    phi_value=phi_cut, method=self.method)

        total_phi = self.pc.compute_phi_geometric_mixture(state)
        result = IITPartition(
            partition_a=best.partition_a, partition_b=best.partition_b,
            phi_value=min(total_phi, phi_min), method=self.method)
        self._best_partitions.append(result)
        self._search_count += 1
        return result

    def _spectral_partition(self, state: np.ndarray) -> IITPartition:
        n = state.shape[0]
        A = np.abs(state)
        L = np.diag(A.sum(axis=1)) - A
        try:
            eigvals, eigvecs = np.linalg.eigh(L)
            fiedler = eigvecs[:, 1]
        except Exception:
            fiedler = np.random.randn(n)

        part_a = [i for i in range(n) if fiedler[i] >= 0]
        part_b = [i for i in range(n) if fiedler[i] < 0]
        if not part_a or not part_b:
            mid = n // 2
            part_a = list(range(mid))
            part_b = list(range(mid, n))

        phi_a = self.pc.compute_phi_geometric_mixture(state[np.ix_(part_a, part_a)])
        phi_b = self.pc.compute_phi_geometric_mixture(state[np.ix_(part_b, part_b)])
        cut_phi = min(phi_a, phi_b)
        result = IITPartition(
            partition_a=part_a, partition_b=part_b,
            phi_value=cut_phi, method=self.method)
        self._best_partitions.append(result)
        self._search_count += 1
        return result

    def _random_search(self, state: np.ndarray, trials: int = 30) -> IITPartition:
        n = state.shape[0]
        phi_min = float('inf')
        best = IITPartition(partition_a=[], partition_b=[],
                             phi_value=0.0, method=self.method)
        rng = np.random.RandomState(42)
        for _ in range(trials):
            indices = rng.permutation(n)
            cut = max(1, n // 2 + rng.randint(-n // 4, n // 4))
            part_a = indices[:cut].tolist()
            part_b = indices[cut:].tolist()
            phi_a = self.pc.compute_phi_geometric_mixture(state[np.ix_(part_a, part_a)])
            phi_b = self.pc.compute_phi_geometric_mixture(state[np.ix_(part_b, part_b)])
            phi_cut = min(phi_a, phi_b)
            if phi_cut < phi_min:
                phi_min = phi_cut
                idx_set_a = part_a
                idx_set_b = part_b
                best = IITPartition(
                    partition_a=idx_set_a, partition_b=idx_set_b,
                    phi_value=phi_cut, method=self.method)
        if best.phi_value == float('inf'):
            mid = n // 2
            best = IITPartition(
                partition_a=list(range(mid)), partition_b=list(range(mid, n)),
                phi_value=self.pc.compute_phi_geometric_mixture(state),
                method=self.method)
        self._best_partitions.append(best)
        self._search_count += 1
        return best

    def _exhaustive_search(self, state: np.ndarray) -> IITPartition:
        n = state.shape[0]
        if n > 12:
            return self._random_search(state, trials=40)
        nodes = list(range(n))
        phi_min = float('inf')
        best = IITPartition(partition_a=[], partition_b=[],
                             phi_value=0.0, method=self.method)
        for size in range(1, n // 2 + 1):
            for combo in combinations(nodes, size):
                part_a = list(combo)
                part_b = [x for x in nodes if x not in part_a]
                phi_a = self.pc.compute_phi_geometric_mixture(state[np.ix_(part_a, part_a)])
                phi_b = self.pc.compute_phi_geometric_mixture(state[np.ix_(part_b, part_b)])
                phi_cut = min(phi_a, phi_b)
                if phi_cut < phi_min:
                    phi_min = phi_cut
                    best = IITPartition(
                        partition_a=part_a, partition_b=part_b,
                        phi_value=phi_cut, method=self.method)
        result = best if best.partition_a else IITPartition(
            partition_a=list(range(n // 2)),
            partition_b=list(range(n // 2, n)),
            phi_value=phi_min, method=self.method)
        self._best_partitions.append(result)
        self._search_count += 1
        return result

    def get_stats(self) -> Dict[str, Any]:
        return {
            "searches": self._search_count,
            "method": self.method.value,
            "best_phi_recent": [p.phi_value for p in self._best_partitions][-10:],
        }


class GNNPhiEstimator:
    def __init__(self, input_dim: int = DEFAULT_NODES, hidden_dim: int = 32):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self._w1 = np.random.randn(input_dim, hidden_dim).astype(np.float32) * 0.1
        self._w2 = np.random.randn(hidden_dim, hidden_dim).astype(np.float32) * 0.1
        self._w3 = np.random.randn(hidden_dim, 1).astype(np.float32) * 0.1
        self._b1 = np.zeros(hidden_dim, dtype=np.float32)
        self._b2 = np.zeros(hidden_dim, dtype=np.float32)
        self._b3 = np.zeros(1, dtype=np.float32)
        self._trained: bool = False
        self._training_samples: int = 0
        self._loss_history: List[float] = []
        self._lock = threading.RLock()

    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    def _message_passing(self, node_features: np.ndarray, adj: np.ndarray) -> np.ndarray:
        deg = np.sum(np.abs(adj), axis=1, keepdims=True)
        deg = np.maximum(deg, 1e-8)
        norm_adj = adj / deg
        return np.dot(norm_adj, node_features)

    def predict(self, state_matrix: np.ndarray) -> float:
        n = min(state_matrix.shape[0], self.input_dim)
        state = np.asarray(state_matrix, dtype=np.float32)[:n, :n]
        adj = np.abs(state)
        degree = np.sum(adj, axis=1, keepdims=True)
        degree = np.maximum(degree, 1e-8)
        node_feat = np.hstack([
            degree,
            np.sum(adj, axis=0, keepdims=True).T,
            np.diag(adj).reshape(-1, 1),
        ])
        if node_feat.shape[1] < self.input_dim:
            pad = self.input_dim - node_feat.shape[1]
            node_feat = np.hstack([node_feat, np.zeros((n, pad), dtype=np.float32)])
        node_feat = node_feat[:self.input_dim, :self.input_dim]
        h = self._message_passing(node_feat, adj[:self.input_dim, :self.input_dim])
        h = h[:self.input_dim, :]
        z = self._relu(np.dot(h, self._w1) + self._b1)
        z = self._relu(np.dot(z, self._w2) + self._b2)
        out = np.dot(z, self._w3) + self._b3
        pooled = float(np.mean(out))
        return float(np.tanh(max(0.0, pooled)))

    def train(self, X_list: List[np.ndarray], y: List[float],
               epochs: int = 50, lr: float = 0.01) -> List[float]:
        if not X_list:
            return []
        losses = []
        y_arr = np.array(y, dtype=np.float32)
        for epoch in range(epochs):
            total_loss = 0.0
            for idx, x in enumerate(X_list):
                pred = self.predict(x)
                error = pred - y_arr[idx]
                total_loss += error ** 2
                grad = 2.0 * error * (1.0 - abs(pred) + 1e-6)
                self._w3 -= lr * grad * np.mean(self._w3, axis=0, keepdims=True) * 0.1
                self._w2 -= lr * grad * np.mean(self._w2, axis=0, keepdims=True) * 0.001
                self._b3 -= lr * grad * 0.01
            loss = total_loss / max(1, len(X_list))
            losses.append(float(loss))
            self._loss_history.append(float(loss))

        self._trained = True
        self._training_samples += len(X_list)
        return losses

    def save(self) -> None:
        try:
            with open(GNN_CACHE_PATH, "w") as f:
                json.dump({
                    "w1": self._w1.tolist(), "w2": self._w2.tolist(),
                    "w3": self._w3.tolist(),
                    "b1": self._b1.tolist(), "b2": self._b2.tolist(),
                    "b3": self._b3.tolist(),
                    "trained": self._trained, "samples": self._training_samples,
                }, f)
        except Exception as e:
            logger.debug("GNN save failed: %s", e)

    def load(self) -> bool:
        if not os.path.exists(GNN_CACHE_PATH):
            return False
        try:
            with open(GNN_CACHE_PATH, "r") as f:
                data = json.load(f)
            self._w1 = np.array(data["w1"], dtype=np.float32)
            self._w2 = np.array(data["w2"], dtype=np.float32)
            self._w3 = np.array(data["w3"], dtype=np.float32)
            self._b1 = np.array(data["b1"], dtype=np.float32)
            self._b2 = np.array(data["b2"], dtype=np.float32)
            self._b3 = np.array(data["b3"], dtype=np.float32)
            self._trained = data.get("trained", False)
            self._training_samples = data.get("samples", 0)
            return True
        except Exception:
            return False

    def get_stats(self) -> Dict[str, Any]:
        return {
            "trained": self._trained,
            "training_samples": self._training_samples,
            "last_loss": self._loss_history[-1] if self._loss_history else None,
        }


class CognitiveMatrixIIT(BaseModule):
    def __init__(self, n_nodes: int = DEFAULT_NODES,
                 partition_method: PartitionSearchMethod = PartitionSearchMethod.HEURISTIC):
        super().__init__(name='CognitiveMatrixIIT')
        self.n_nodes = n_nodes
        self.state_matrix = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        self.attention_mask = np.ones((n_nodes, n_nodes), dtype=np.float32) * 0.1
        self._phi_computer = PhiComputer(max_nodes=n_nodes)
        self._mip_searcher = MIPSearcher(self._phi_computer, max_nodes=n_nodes,
                                          method=partition_method)
        self._gnn = GNNPhiEstimator(input_dim=n_nodes, hidden_dim=min(32, n_nodes // 2))
        self._gnn.load()

        self._phi_history: deque = deque(maxlen=PHI_HISTORY_SIZE)
        self._state_history: deque = deque(maxlen=STATE_HISTORY_MAX)
        self._current_iit_state: Optional[IITState] = None

        self.energy: float = 1.0
        self.phi_effective: float = 0.5
        self.curiosity: float = 0.5
        self.trust: float = 0.5
        self.attention: float = 0.8
        self.fatigue: float = 0.0
        self.tick: int = 0
        self._lock = threading.RLock()
        self._stats: Dict[str, Any] = {"iit_cycles": 0, "gnn_predictions": 0,
                                         "mip_searches": 0, "reinforcements": 0}
        self._mode: str = "dual"

    def update_from_agent_state(self,
                                 mental_state: Dict[str, float],
                                 concepts: Optional[Dict[str, Any]] = None,
                                 memories: Optional[List[Dict[str, Any]]] = None) -> Dict[str, float]:
        with self._lock:
            self.energy = float(mental_state.get("energy", 0.5))
            self.curiosity = float(mental_state.get("curiosity", 0.5))
            self.trust = float(mental_state.get("trust", 0.5))
            self.attention = float(mental_state.get("attention", 0.5))
            self.fatigue = float(mental_state.get("fatigue", 0.0))
            self.tick += 1

        phi_values = self.compute_phi()
        self.phi_effective = phi_values["phi_effective"]

        if self._mode == "phi_primary":
            self.energy = self.phi_effective

        return phi_values

    def compute_phi(self,
                     explicit_state: Optional[np.ndarray] = None,
                     pi: Optional[np.ndarray] = None) -> Dict[str, float]:
        state = explicit_state if explicit_state is not None else self.state_matrix
        with self._lock:
            self._stats["iit_cycles"] += 1
            self._state_history.append(state.copy())

        all_phi = self._phi_computer.compute_phi_all(state, pi)

        partition = self._mip_searcher.search(state)
        phi_max = all_phi["phi_mixture"]
        phi_cut = partition.phi_value

        if self._gnn._trained:
            try:
                phi_gnn = self._gnn.predict(state)
                self._stats["gnn_predictions"] += 1
            except Exception:
                phi_gnn = phi_max
        else:
            phi_gnn = phi_max

        phi_effective = float(np.tanh(phi_max * 0.45 + phi_gnn * 0.25 + (1.0 - phi_cut) * 0.30))

        pa = partition.partition_a if partition and partition.partition_a else []
        pb = partition.partition_b if partition and partition.partition_b else []
        if pa and pb:
            part_a_mat = state[np.ix_(pa, pa)]
            part_b_mat = state[np.ix_(pb, pb)]
            phi_standard = self._phi_computer.compute_standard_phi(
                state, [part_a_mat, part_b_mat])
        else:
            phi_standard = self._phi_computer.compute_standard_phi(state, [])

        complexity = float(np.log1p(np.count_nonzero(state)))
        integration_ratio = phi_max / max(GEO_EPSILON, phi_cut + GEO_EPSILON)
        entropy_val = float(-np.sum(np.abs(state / max(GEO_EPSILON, np.sum(np.abs(state)) + GEO_EPSILON)) *
                                     np.log(np.abs(state / max(GEO_EPSILON, np.sum(np.abs(state)) + GEO_EPSILON)) + GEO_EPSILON)))

        iit_state = IITState(
            phi_max=phi_max,
            phi_current=phi_max,
            phi_effective=phi_effective,
            partition=partition,
            phi_trajectory=list(self._phi_history),
            state_matrix=state.copy(),
            causal_matrix=_build_tpm(state, noise=0.1),
            complexity=complexity,
            integration_ratio=integration_ratio,
            entropy=entropy_val,
        )

        with self._lock:
            self._phi_history.append(phi_effective)
            self._current_iit_state = iit_state

        return {
            "phi_max": phi_max,
            "phi_current": all_phi["phi_mixture"],
            "phi_effective": phi_effective,
            "phi_standard": phi_standard,
            "phi_geometric": all_phi["phi_geometric"],
            "phi_stochastic": all_phi["phi_stochastic"],
            "phi_gaussian": all_phi["phi_gaussian"],
            "phi_mixture": all_phi["phi_mixture"],
            "phi_gnn": phi_gnn,
            "phi_cut": phi_cut,
            "integration_ratio": integration_ratio,
            "complexity": complexity,
            "entropy": entropy_val,
            "tick": self.tick,
        }

    def reinforce(self, target_phi: float = 0.7,
                   learning_rate: float = 0.01) -> Dict[str, Any]:
        with self._lock:
            self._stats["reinforcements"] += 1
            current = self.phi_effective
            delta = target_phi - current
            if delta <= 0:
                return {"reinforced": False, "delta": delta}
            boost = np.tanh(delta) * learning_rate
            reward = np.outer(
                self.attention_mask.sum(axis=1),
                self.attention_mask.sum(axis=0))
            reward = reward / max(1e-8, np.sum(np.abs(reward)))
            self.state_matrix += boost * reward.astype(np.float32)
            self.state_matrix = np.clip(self.state_matrix, -1.0, 1.0)
            self.curiosity = min(1.0, self.curiosity + boost * 0.1)
            self._phi_history.append(
                self._phi_computer.compute_phi_geometric_mixture(self.state_matrix))
            return {"reinforced": True, "delta": float(delta), "boost": float(boost)}

    def set_mode(self, mode: str) -> None:
        self._mode = mode

    def get_consciousness_level(self) -> str:
        phi = self.phi_effective
        energy = self.energy
        if phi > 0.7 and energy > 0.3:
            return "INTEGRATED"
        elif phi > 0.55:
            return "AWARE"
        elif phi > 0.35:
            return "COHERENT"
        elif phi > 0.18:
            return "FRAGMENTED"
        else:
            return "MINIMAL"

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "phi_effective": self.phi_effective,
            "energy": self.energy,
            "phi_geometric": self._phi_computer.compute_phi_geometric(self.state_matrix),
            "consciousness_level": self.get_consciousness_level(),
            "tick": self.tick,
            "mode": self._mode,
            "integration_ratio": 0.0,
            "complexity": 0.0,
        }
        if self._current_iit_state:
            result["integration_ratio"] = self._current_iit_state.integration_ratio
            result["complexity"] = self._current_iit_state.complexity
        return result

    def get_phi_trajectory(self) -> List[float]:
        with self._lock:
            return list(self._phi_history)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            stats = dict(self._stats)
            phi_traj = list(self._phi_history)
            stats["phi_mean"] = round(float(np.mean(phi_traj)), 4) if phi_traj else 0.0
            stats["phi_std"] = round(float(np.std(phi_traj)), 4) if len(phi_traj) > 1 else 0.0
            stats["phi_trend"] = round(float(np.polyfit(range(len(phi_traj)), phi_traj, 1)[0]), 6) if len(phi_traj) >= 3 else 0.0
            stats["phi_current"] = round(self.phi_effective, 4)
            stats["consciousness"] = self.get_consciousness_level()
            stats["mode"] = self._mode
            stats["mip"] = self._mip_searcher.get_stats()
            stats["gnn"] = self._gnn.get_stats()
        return stats

    def train_gnn(self, epochs: int = 50) -> List[float]:
        X_list = list(self._state_history)
        if len(X_list) < 5:
            return []
        pc = self._phi_computer
        y = [pc.compute_phi_geometric_mixture(x) for x in X_list]
        losses = self._gnn.train(X_list, y, epochs=epochs, lr=0.01)
        self._gnn.save()
        return losses


def phi_max_fitness(cognitive_matrix: CognitiveMatrixIIT,
                     state: Optional[np.ndarray] = None,
                     n_trials: int = 3) -> float:
    base_phi = cognitive_matrix.phi_effective
    improvements = []
    original = cognitive_matrix.state_matrix.copy()
    try:
        for _ in range(n_trials):
            cognitive_matrix.reinforce(target_phi=0.9, learning_rate=0.02)
            phi_vals = cognitive_matrix.compute_phi(explicit_state=state)
            improvements.append(phi_vals["phi_effective"])
    finally:
        cognitive_matrix.state_matrix = original
    max_phi = max(improvements) if improvements else base_phi
    stability = 1.0 / (1.0 + np.std(improvements)) if len(improvements) > 1 else 1.0
    return float(np.tanh(max_phi * 0.7 + stability * 0.3))


def demo_iit():
    print("""
╔══════════════════════════════════════════════════════╗
║   🧠 IIT 整合信息理论与认知矩阵深度融合 Demo            ║
║                                                      ║
║   ① Φ 四大近似计算 (几何/随机/高斯/混合)                ║
║   ② MIP 搜索 (启发式/谱分割/随机采样)                  ║
║   ③ GNN 快速Φ估计器 (消息传递+训练)                    ║
║   ④ CognitiveMatrixIIT (Φ替代能量 + 双轨验证)         ║
║   ⑤ Φ-max 遗传适应度函数                               ║
╚══════════════════════════════════════════════════════╝
""")

    def section(t):
        return print(f"\n─ {t} ─")

    section("① Φ 四大近似计算")

    rng = np.random.RandomState(42)

    n = 32
    low_state = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        low_state[i, i] = rng.uniform(0.1, 0.3)
        if i > 0:
            low_state[i, i - 1] = rng.uniform(0.01, 0.05)
            low_state[i - 1, i] = rng.uniform(0.01, 0.05)

    high_state = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        high_state[i, i] = rng.uniform(0.3, 0.7)
        for j in range(n):
            if i != j:
                high_state[i, j] = rng.uniform(0.05, 0.25)

    blank_state = np.zeros((n, n), dtype=np.float32)

    pc = PhiComputer(max_nodes=n)
    for label, state in [("低整合态", low_state), ("高整合态", high_state)]:
        phi = pc.compute_phi_all(state)
        print(f"  {label}:")
        print(f"    geo={phi['phi_geometric']:.4f} stoch={phi['phi_stochastic']:.4f} "
              f"gauss={phi['phi_gaussian']:.4f} mix={phi['phi_mixture']:.4f}")

    section("② MIP 搜索 (最小信息分割)")

    for method in [PartitionSearchMethod.RANDOM_SAMPLING,
                    PartitionSearchMethod.HEURISTIC,
                    PartitionSearchMethod.SPECTRAL]:
        mip = MIPSearcher(pc, max_nodes=n, method=method)
        part = mip.search(high_state)
        full_phi = pc.compute_phi_geometric_mixture(high_state)
        print(f"  {method.value:20s}: Φ_full={full_phi:.4f} Φ_cut={part.phi_value:.4f} "
              f"|A|={len(part.partition_a)} |B|={len(part.partition_b)}")

    section("③ GNN 快速Φ估计器")

    gnn = GNNPhiEstimator(input_dim=n, hidden_dim=16)
    X_list = [low_state, high_state]
    y = [pc.compute_phi_geometric_mixture(s) for s in X_list]
    for _ in range(5):
        X_list.append(np.abs(rng.randn(n, n).astype(np.float32) * 0.3))
        y.append(pc.compute_phi_geometric_mixture(X_list[-1]))

    losses = gnn.train(X_list, y, epochs=40, lr=0.01)
    pred = gnn.predict(high_state)
    print(f"  训练损失: {losses[0]:.4f} → {losses[-1]:.6f}")
    print(f"  高整合态预测: Φ={pred:.4f} (真值={y[1]:.4f})")

    section("④ CognitiveMatrixIIT: Φ 替代能量")

    cm = CognitiveMatrixIIT(n_nodes=n)
    cm.state_matrix = high_state.copy()
    mental = {"energy": 0.7, "curiosity": 0.6, "trust": 0.8,
              "attention": 0.7, "fatigue": 0.1}

    phi_vals = cm.update_from_agent_state(mental)
    print(f"  Φ_effective = {phi_vals['phi_effective']:.4f}")
    print(f"  Φ_mixture   = {phi_vals['phi_mixture']:.4f}")
    print(f"  Φ_GNNot_yet = {phi_vals['phi_gnn']:.4f}")
    print(f"  integration_ratio = {phi_vals['integration_ratio']:.2f}")
    print(f"  意识水平: {cm.get_consciousness_level()}")

    section("⑤ 强化反馈: Φ ← Φ_target")

    r = cm.reinforce(target_phi=0.85, learning_rate=0.05)
    print(f"  强化: {r['reinforced']} | delta={r.get('delta', 0):.4f}")

    phi2 = cm.compute_phi()
    print(f"  强化后 Φ_effective = {phi2['phi_effective']:.4f}")
    print(f"  能量(E) = {cm.energy:.4f} → Φ替代后 = {cm.phi_effective:.4f}")

    section("⑥ Φ-max 遗传适应度函数")

    fitness = phi_max_fitness(cm, n_trials=5)
    print(f"  Φ_max 适应度 = {fitness:.4f}")
    print(f"  Φ 轨迹 ({len(cm.get_phi_trajectory())} 步): "
          f"{[round(x, 3) for x in cm.get_phi_trajectory()[-8:]]}")

    section("⑦ 三状态对比：空白 → 低 → 高")

    cm2 = CognitiveMatrixIIT(n_nodes=16)
    cm2.state_matrix = blank_state[:16, :16].copy()
    phi_bl = cm2.compute_phi()
    print(f"  空白矩阵: Φ={phi_bl['phi_effective']:.4f} [{cm2.get_consciousness_level()}]")

    cm2.state_matrix = low_state[:16, :16].copy()
    phi_low = cm2.compute_phi()
    print(f"  低整合(对角): Φ={phi_low['phi_effective']:.4f} [{cm2.get_consciousness_level()}]")

    cm2.state_matrix = high_state[:16, :16].copy()
    phi_high2 = cm2.compute_phi()
    print(f"  高整合(全耦合): Φ={phi_high2['phi_effective']:.4f} [{cm2.get_consciousness_level()}]")
    check = phi_high2['phi_mixture'] > phi_low['phi_mixture']
    print(f"  Φ(high) {'>' if check else '<='} Φ(low) → {'✅ 正序' if check else '⚠️ 逆序'}")

    section("⑧ 双轨模式: 能量 vs Φ 并行")

    cm3 = CognitiveMatrixIIT(n_nodes=16)
    cm3.state_matrix = high_state[:16, :16]

    print(f"  dual 模式: energy={cm3.energy:.3f} Φ={cm3.phi_effective:.3f}")

    cm3.set_mode("phi_primary")
    cm3.update_from_agent_state({"energy": 0.5, "curiosity": 0.5, "trust": 0.5,
                                   "attention": 0.5, "fatigue": 0.0})
    print(f"  Φ_primary: energy→Φ={cm3.energy:.3f} Φ_eff={cm3.phi_effective:.3f}")
    print(f"  意识水平: {cm3.get_consciousness_level()}")

    print("\n✅ IIT 整合信息理论深度融合 Demo 完成")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_iit()
