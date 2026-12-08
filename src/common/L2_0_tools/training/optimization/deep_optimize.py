from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
import logging
import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    from numba import jit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def jit(**kwargs):
        return lambda f: f
    prange = range

DEFAULT_KEEP_RATIO = 0.15
ENERGY_BROADEN = 0.6
ENTROPY_CLUSTER = 0.3
ATTENTION_TOP_N = 16


class ContentDrivenSparsity(ToolBase):
    def __init__(self, keep_ratio: float = DEFAULT_KEEP_RATIO,
                 energy_broaden: float = ENERGY_BROADEN,
                 entropy_cluster: float = ENTROPY_CLUSTER,
                 attention_top_n: int = ATTENTION_TOP_N):
        self.keep_ratio = keep_ratio
        self.energy_broaden = energy_broaden
        self.entropy_cluster = entropy_cluster
        self.attention_top_n = attention_top_n
        self._prev_mask: Optional[np.ndarray] = None
        self._prev_energy: float = 0.0
        self._stats: Dict[str, Any] = {"masks_generated": 0, "avg_keep_ratio": 0.0,
                                         "total": 0}

    def generate_mask(self, seq_len: int,
                       energy: float = 0.5,
                       attention_dist: Optional[np.ndarray] = None,
                       entropy: float = 0.5) -> np.ndarray:
        self._stats["total"] += 1
        mask = np.zeros((seq_len, seq_len), dtype=np.float32)
        if energy > self.energy_broaden:
            window = max(2, int(seq_len * min(1.0, energy)))
            for i in range(seq_len):
                start = max(0, i - window // 2)
                end = min(seq_len, i + window // 2 + 1)
                mask[i, start:end] = 0.7
        else:
            window = max(2, int(seq_len * 0.15))
            for i in range(seq_len):
                start = max(0, i - window // 2)
                end = min(seq_len, i + window // 2 + 1)
                mask[i, start:end] = 0.7
        if attention_dist is not None and len(attention_dist) > 0:
            attn = np.asarray(attention_dist, dtype=np.float32)[:seq_len]
            if attn.max() > 0:
                attn_norm = attn / (attn.max() + 1e-8)
                top_k = min(self.attention_top_n, seq_len)
                top_indices = np.argpartition(attn_norm, -top_k)[-top_k:]
                for idx in top_indices:
                    mask[idx, :] = np.maximum(mask[idx, :], 0.6)
                    mask[:, idx] = np.maximum(mask[:, idx], 0.6)
        if entropy > self.entropy_cluster:
            chunk = max(4, seq_len // 4)
            bridge_width = min(chunk // 2, 8)
            for c_start in range(0, seq_len - chunk, chunk):
                c_end = c_start + chunk
                for offset in range(bridge_width):
                    src = c_end - 1 - offset
                    dst = min(c_end + offset, seq_len - 1)
                    if 0 <= src < seq_len and 0 <= dst < seq_len:
                        mask[src, dst] = 0.6
                        mask[dst, src] = 0.6
        keep = np.mean(mask > 0.5)
        self._stats["avg_keep_ratio"] = (self._stats["avg_keep_ratio"] *
                                         (self._stats["total"] - 1) + keep) / self._stats["total"]
        self._stats["masks_generated"] += 1
        self._prev_mask = mask
        self._prev_energy = energy
        return mask

    def generate_mask_from_signals(self, seq_len: int,
                                    cognitive_signals: Dict[str, Any]) -> np.ndarray:
        energy = cognitive_signals.get("energy", 0.5)
        attention = cognitive_signals.get("attention", None)
        entropy_val = cognitive_signals.get("entropy", 0.5)
        return self.generate_mask(seq_len, energy=energy,
                                   attention_dist=attention, entropy=entropy_val)

    def get_stats(self) -> Dict[str, Any]:
        stats = dict(self._stats)
        energy_level = "broad" if self._prev_energy > self.energy_broaden else "narrow"
        stats["current_mode"] = energy_level
        return stats


def _try_compile(*args, **kwargs):
    pass


class NumbaJITKernels(ToolBase):
    def __init__(self):
        self._compiled: Dict[str, bool] = {}
        self._stats: Dict[str, Any] = {"lif_calls": 0, "laplacian_calls": 0,
                                         "stdp_calls": 0, "numba_enabled": HAS_NUMBA}
        self._lif = self._lif_python
        self._laplacian = self._laplacian_python
        self._stdp_w = self._stdp_python
        self._softmax = self._softmax_python
        if HAS_NUMBA:
            self._compile_all()

    def _compile_all(self) -> None:
        try:
            self._lif = self._lif_numba
            self._compiled["lif"] = True
        except Exception as e:
            logger.debug("numba LIF compile skipped: %s", e)
        try:
            self._laplacian = self._laplacian_numba
            self._compiled["laplacian"] = True
        except Exception as e:
            logger.debug("numba laplacian compile skipped: %s", e)
        try:
            self._stdp_w = self._stdp_numba
            self._compiled["stdp"] = True
        except Exception as e:
            logger.debug("numba STDP compile skipped: %s", e)
        try:
            self._softmax = self._softmax_numba
            self._compiled["softmax"] = True
        except Exception as e:
            logger.debug("numba softmax compile skipped: %s", e)

    @staticmethod
    def _lif_python(V: np.ndarray, I_syn: np.ndarray,
                     I_adapt: np.ndarray, active: np.ndarray,
                     dt: float, tau_m: float, tau_adapt: float,
                     threshold: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        dv = (-V + I_syn - I_adapt) * (dt / tau_m)
        V_new = V + dv * active.astype(np.float32)
        I_adapt_new = I_adapt * math.exp(-dt / tau_adapt)
        spikes = (V_new > threshold) & (active > 0)
        V_new = np.where(spikes, 0.0, V_new)
        return V_new.astype(np.float32), I_adapt_new.astype(np.float32), spikes

    @staticmethod
    def _laplacian_python(field: np.ndarray,
                           laplacian: np.ndarray, h: int, w: int) -> np.ndarray:
        flat = field.ravel().astype(np.float64)
        result_flat = laplacian @ flat
        return result_flat.reshape(h, w).astype(np.float32)

    @staticmethod
    def _stdp_python(W: np.ndarray, pre: np.ndarray, post: np.ndarray,
                      pre_trace: np.ndarray, post_trace: np.ndarray,
                      lr: float, a_plus: float, a_minus: float,
                      n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        delta = np.zeros_like(W)
        for j in range(n):
            if post[j] > 0:
                delta[j, :] += a_plus * pre_trace
            if pre[j] > 0:
                delta[:, j] -= a_minus * post_trace
        W_new = W + lr * delta
        np.fill_diagonal(W_new, 0.0)
        W_new = np.clip(W_new, -1.0, 1.0)
        return W_new.astype(np.float32), pre_trace.astype(np.float32), post_trace.astype(np.float32)

    @staticmethod
    def _softmax_python(x: np.ndarray, axis: int = -1) -> np.ndarray:
        x_max = np.max(x, axis=axis, keepdims=True)
        e_x = np.exp((x - x_max).astype(np.float64))
        return (e_x / (e_x.sum(axis=axis, keepdims=True) + 1e-8)).astype(np.float32)

    @staticmethod
    @jit(nopython=True)
    def _lif_numba(V, I_syn, I_adapt, active, dt, tau_m, tau_adapt, threshold):
        n, m = V.shape
        dv = (-V + I_syn - I_adapt) * (dt / tau_m)
        V_new = V + dv * active.astype(np.float32)
        I_adapt_new = I_adapt * math.exp(-dt / tau_adapt)
        spikes = np.zeros((n, m), dtype=np.bool_)
        for i in range(n):
            for j in range(m):
                if V_new[i, j] > threshold and active[i, j] > 0:
                    spikes[i, j] = True
                    V_new[i, j] = 0.0
        return V_new.astype(np.float32), I_adapt_new.astype(np.float32), spikes

    @staticmethod
    @jit(nopython=True)
    def _laplacian_numba(field, laplacian, h, w):
        n = h * w
        flat = field.ravel().astype(np.float64)
        result = np.zeros(n, dtype=np.float64)
        for i in range(n):
            s = 0.0
            for j in range(n):
                s += laplacian[i, j] * flat[j]
            result[i] = s
        return result.reshape(h, w).astype(np.float32)

    @staticmethod
    @jit(nopython=True)
    def _stdp_numba(W, pre, post, pre_trace, post_trace, lr, a_plus, a_minus, n):
        delta = np.zeros_like(W)
        for j in range(n):
            if post[j] > 0.0:
                for k in range(n):
                    delta[j, k] += a_plus * pre_trace[k]
            if pre[j] > 0.0:
                for k in range(n):
                    delta[k, j] -= a_minus * post_trace[k]
        for i in range(n):
            for j in range(n):
                W[i, j] += lr * delta[i, j]
                if W[i, j] > 1.0:
                    W[i, j] = 1.0
                elif W[i, j] < -1.0:
                    W[i, j] = -1.0
        for i in range(n):
            W[i, i] = 0.0
        return W.astype(np.float32), pre_trace.astype(np.float32), post_trace.astype(np.float32)

    @staticmethod
    @jit(nopython=True)
    def _softmax_numba(x, axis=-1):
        n, m = x.shape
        out = np.zeros((n, m), dtype=np.float32)
        for i in range(n):
            max_val = x[i, 0]
            for j in range(1, m):
                if x[i, j] > max_val:
                    max_val = x[i, j]
            s = 0.0
            for j in range(m):
                out[i, j] = math.exp(x[i, j] - max_val)
                s += out[i, j]
            s += 1e-8
            for j in range(m):
                out[i, j] = out[i, j] / s
        return out

    def lif_step(self, V: np.ndarray, I_syn: np.ndarray,
                  I_adapt: np.ndarray, active: np.ndarray,
                  dt: float = 1.0, tau_m: float = 10.0,
                  tau_adapt: float = 50.0,
                  threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._stats["lif_calls"] += 1
        return self._lif(V, I_syn, I_adapt, active, dt, tau_m, tau_adapt, threshold)

    def laplacian_apply(self, field: np.ndarray,
                         laplacian: np.ndarray,
                         h: int, w: int) -> np.ndarray:
        self._stats["laplacian_calls"] += 1
        return self._laplacian(field, laplacian, h, w)

    def stdp_update(self, W: np.ndarray, pre: np.ndarray, post: np.ndarray,
                     pre_trace: np.ndarray, post_trace: np.ndarray,
                     lr: float = 0.005, a_plus: float = 0.01,
                     a_minus: float = 0.012) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._stats["stdp_calls"] += 1
        n = min(len(pre), len(post), W.shape[0])
        return self._stdp_w(W, pre, post, pre_trace, post_trace, lr, a_plus, a_minus, n)

    def softmax(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        return self._softmax(x, axis)

    def benchmark(self, iterations: int = 100) -> Dict[str, float]:
        n = 64
        V = np.random.randn(n, n).astype(np.float32)
        I = np.zeros((n, n), dtype=np.float32)
        A = np.zeros((n, n), dtype=np.float32)
        active_arr = np.ones((n, n), dtype=np.int32)
        W = np.random.randn(n, n).astype(np.float32)
        pre = np.random.randn(n).astype(np.float32)
        post = np.random.randn(n).astype(np.float32)
        pt = np.random.randn(n).astype(np.float32)
        pot = np.random.randn(n).astype(np.float32)

        t0 = time.perf_counter()
        for _ in range(iterations):
            self._lif_python(V, I, A, active_arr, 1.0, 10.0, 50.0, 0.5)
        t1 = time.perf_counter()

        t2 = time.perf_counter()
        for _ in range(iterations):
            self.lif_step(V, I, A, active_arr, 1.0, 10.0, 50.0, 0.5)
        t3 = time.perf_counter()

        t4 = time.perf_counter()
        for _ in range(iterations):
            self._stdp_python(W, pre, post, pt, pot, 0.005, 0.01, 0.012, n)
        t5 = time.perf_counter()

        t6 = time.perf_counter()
        for _ in range(iterations):
            self.stdp_update(W, pre, post, pt, pot, 0.005, 0.01, 0.012)
        t7 = time.perf_counter()

        return {
            "lif_python_ms": round((t1 - t0) / iterations * 1000, 4),
            "lif_accel_ms": round((t3 - t2) / iterations * 1000, 4),
            "lif_speedup": round((t1 - t0) / max(1e-9, (t3 - t2)), 1),
            "stdp_python_ms": round((t5 - t4) / iterations * 1000, 4),
            "stdp_accel_ms": round((t7 - t6) / iterations * 1000, 4),
            "stdp_speedup": round((t5 - t4) / max(1e-9, (t7 - t6)), 1),
            "numba_enabled": HAS_NUMBA,
        }

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)
