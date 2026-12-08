from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

HAS_FLOAT16 = hasattr(np, 'float16')
FLOAT_STORAGE = np.float16 if HAS_FLOAT16 else np.float32
SPARSE_UPDATE_THRESHOLD = 0.01
EVENT_CHANGE_THRESHOLD = 0.05
FREQ_KEEP_RATIO = 0.25
OPTICAL_DOWNSAMPLE = 4
ADAPTIVE_GRID_THRESHOLD = 0.1
MMAP_CHUNK_SIZE = 64 * 1024 * 1024


class CognitiveMatrixOptimizer(ToolBase):
    def __init__(self, matrix_shape: Tuple[int, ...] = (64, 128, 64, 240),
                 sparse_threshold: float = SPARSE_UPDATE_THRESHOLD,
                 change_threshold: float = EVENT_CHANGE_THRESHOLD,
                 freq_keep_ratio: float = FREQ_KEEP_RATIO):
        self.matrix_shape = matrix_shape
        self.sparse_threshold = sparse_threshold
        self.change_threshold = change_threshold
        self.freq_keep_ratio = freq_keep_ratio
        self._prev_slice: Optional[np.ndarray] = None
        self._update_mask: Optional[np.ndarray] = None
        self._freq_basis: Optional[np.ndarray] = None
        self._freq_indices: Optional[np.ndarray] = None
        self._stats: Dict[str, Any] = {"sparse_skips": 0, "event_skips": 0,
                                         "total_updates": 0, "precision": "float32"}
        self._use_fp16: bool = HAS_FLOAT16

    def _to_storage(self, arr: np.ndarray) -> np.ndarray:
        if self._use_fp16 and arr.dtype == np.float32:
            return arr.astype(FLOAT_STORAGE)
        return arr

    def _to_compute(self, arr: np.ndarray) -> np.ndarray:
        if arr.dtype == FLOAT_STORAGE and FLOAT_STORAGE != np.float32:
            return arr.astype(np.float32)
        return arr

    def should_update(self, new_slice: np.ndarray) -> Tuple[bool, str]:
        s = new_slice.reshape(self.matrix_shape[1:])
        self._stats["total_updates"] += 1
        if self._prev_slice is None:
            self._prev_slice = s.astype(np.float32)
            self._update_mask = np.ones(s.shape, dtype=np.bool_)
            return True, "initial"
        diff = np.abs(s.astype(np.float32) - self._prev_slice)
        max_diff = float(np.max(diff))
        if max_diff < self.change_threshold:
            self._stats["event_skips"] += 1
            return False, "event_skip"
        self._update_mask = diff > self.sparse_threshold
        sparsity = 1.0 - np.mean(self._update_mask)
        if sparsity > 0.5:
            self._stats["sparse_skips"] += 1
        self._prev_slice = s.astype(np.float32)
        return True, "sparse" if sparsity > 0.5 else "full"

    def sparse_apply(self, matrix: np.ndarray, time_idx: int,
                     new_slice: np.ndarray) -> np.ndarray:
        current = matrix[time_idx]
        if self._update_mask is not None and self._update_mask.shape == current.shape:
            current[self._update_mask] = new_slice[self._update_mask]
        else:
            current[:] = new_slice
        return matrix

    def spectral_reduce(self, signal: np.ndarray) -> Tuple[np.ndarray, int]:
        flat = signal.flatten()
        freq = np.fft.rfft(flat)
        mag = np.abs(freq)
        keep_k = max(2, int(len(mag) * self.freq_keep_ratio))
        top_indices = np.argpartition(mag, -keep_k)[-keep_k:]
        self._freq_indices = top_indices
        reduced = freq[top_indices]
        return reduced.astype(np.complex64), keep_k

    def spectral_reconstruct(self, reduced: np.ndarray,
                              original_shape: Tuple[int, ...], original_len: int) -> np.ndarray:
        if self._freq_indices is None:
            return np.zeros(original_shape, dtype=np.float32)
        full_freq = np.zeros(original_len // 2 + 1, dtype=np.complex64)
        full_freq[self._freq_indices] = reduced
        reconstructed = np.fft.irfft(full_freq, n=original_len)
        return reconstructed.reshape(original_shape).astype(np.float32)

    def get_stats(self) -> Dict[str, Any]:
        total = max(1, self._stats["total_updates"])
        stats = dict(self._stats)
        stats["sparse_ratio"] = round(self._stats["sparse_skips"] / total, 3)
        stats["event_skip_ratio"] = round(self._stats["event_skips"] / total, 3)
        stats["fp16_enabled"] = self._use_fp16
        stats["memory_saved"] = "50%" if self._use_fp16 else "0%"
        return stats

    def enable_fp16(self) -> None:
        self._use_fp16 = True
        self._stats["precision"] = "float16"

    def disable_fp16(self) -> None:
        self._use_fp16 = False
        self._stats["precision"] = "float32"


class WorldModelAccelerator(ToolBase):
    def __init__(self, grid_resolution: Tuple[int, int] = (64, 64),
                 adaptive_threshold: float = ADAPTIVE_GRID_THRESHOLD,
                 optical_downsample: int = OPTICAL_DOWNSAMPLE):
        self.grid_resolution = grid_resolution
        self.adaptive_threshold = adaptive_threshold
        self.optical_downsample = optical_downsample
        self._laplacian: Optional[np.ndarray] = None
        self._gradient_x: Optional[np.ndarray] = None
        self._gradient_y: Optional[np.ndarray] = None
        self._divergence: Optional[np.ndarray] = None
        self._active_mask: Optional[np.ndarray] = None
        self._dt_current: float = 0.01
        self._dt_min: float = 0.001
        self._dt_max: float = 0.1
        self._prev_gradient_norm: float = 0.0
        self._stats: Dict[str, Any] = {"adaptive_grid_applied": 0,
                                         "dt_adjustments": 0,
                                         "optical_skips": 0,
                                         "total_steps": 0}

    def precompute_operators(self) -> None:
        h, w = self.grid_resolution
        self._laplacian = np.zeros((h * w, h * w), dtype=np.float32)
        for i in range(h):
            for j in range(w):
                idx = i * w + j
                self._laplacian[idx, idx] = -4.0
                if i > 0:
                    self._laplacian[idx, (i - 1) * w + j] = 1.0
                if i < h - 1:
                    self._laplacian[idx, (i + 1) * w + j] = 1.0
                if j > 0:
                    self._laplacian[idx, i * w + (j - 1)] = 1.0
                if j < w - 1:
                    self._laplacian[idx, i * w + (j + 1)] = 1.0

    def compute_adaptive_mask(self, gradient_field: np.ndarray) -> np.ndarray:
        grad_norm = np.linalg.norm(gradient_field.reshape(-1, 2), axis=1)
        grad_norm_2d = grad_norm.reshape(self.grid_resolution)
        active = grad_norm_2d > self.adaptive_threshold
        result = np.zeros_like(active)
        result[active] = True
        result[::2, ::2] = True
        self._active_mask = result
        self._stats["adaptive_grid_applied"] += 1
        return result

    def apply_diffusion(self, field: np.ndarray, dt: float = 0.01) -> np.ndarray:
        if self._laplacian is None:
            self.precompute_operators()
        flat = field.flatten()
        laplacian_result = self._laplacian @ flat
        result = flat + dt * 0.1 * laplacian_result
        return result.reshape(field.shape).astype(np.float32)

    def adapt_timestep(self, gradient_norm: float) -> float:
        self._stats["total_steps"] += 1
        if self._prev_gradient_norm > 0:
            ratio = gradient_norm / max(self._prev_gradient_norm, 1e-8)
            if ratio > 1.5:
                self._dt_current = max(self._dt_min, self._dt_current * 0.5)
                self._stats["dt_adjustments"] += 1
            elif ratio < 0.5:
                self._dt_current = min(self._dt_max, self._dt_current * 1.5)
                self._stats["dt_adjustments"] += 1
        self._prev_gradient_norm = gradient_norm
        return self._dt_current

    def downsample_optical_flow(self, frame: np.ndarray) -> np.ndarray:
        if self.optical_downsample > 1:
            h, w = frame.shape[:2]
            new_h, new_w = h // self.optical_downsample, w // self.optical_downsample
            if frame.ndim == 3:
                result = np.zeros((new_h, new_w, frame.shape[2]), dtype=frame.dtype)
                for c in range(frame.shape[2]):
                    result[:, :, c] = frame[::self.optical_downsample,
                                              ::self.optical_downsample, c]
            else:
                result = frame[::self.optical_downsample, ::self.optical_downsample]
            return result
        return frame

    def upsample_field(self, field: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        if field.shape[:2] == target_shape:
            return field
        factor = target_shape[0] // field.shape[0]
        if field.ndim == 2:
            return np.repeat(np.repeat(field, factor, axis=0), factor, axis=1)
        return field

    def get_stats(self) -> Dict[str, Any]:
        total = max(1, self._stats["total_steps"])
        return {
            "adaptive_grid_ratio": round(self._stats["adaptive_grid_applied"] / total, 3),
            "dt_adjustment_rate": round(self._stats["dt_adjustments"] / total, 3),
            "current_dt": round(self._dt_current, 4),
            "optical_downsample": self.optical_downsample,
        }


class StorageIOOptimizer(ToolBase):
    def __init__(self, storage_dir: str = "data", async_enabled: bool = True,
                 quantize_to_int8: bool = True):
        self.storage_dir = storage_dir
        self.async_enabled = async_enabled
        self.quantize_to_int8 = quantize_to_int8
        self._diffs: Dict[str, List[Dict[str, Any]]] = {}
        self._mmap_cache: Dict[str, np.ndarray] = {}
        self._async_queue: deque = deque(maxlen=50)
        self._async_thread: Optional[threading.Thread] = None
        self._async_running: bool = False
        self._stats: Dict[str, Any] = {"diff_saved": 0, "full_saved": 0,
                                         "mmap_loaded": 0, "quantized": 0,
                                         "bytes_diff_saved": 0, "bytes_full": 0}
        os.makedirs(storage_dir, exist_ok=True)

    def save_diff(self, name: str, current: np.ndarray) -> str:
        diff_path = os.path.join(self.storage_dir, f"{name}_diff.npy")
        full_path = os.path.join(self.storage_dir, f"{name}.npy")
        meta_path = os.path.join(self.storage_dir, f"{name}_diff_meta.json")
        if os.path.exists(full_path) and os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                previous = np.load(full_path)
                diff = (current - previous).astype(np.float32)
                nonzero = np.count_nonzero(diff)
                total = diff.size
                if nonzero < total * 0.3:
                    indices = np.nonzero(diff)
                    sparse_data = {
                        "shape": list(current.shape),
                        "values": diff[indices].tolist(),
                        "indices": [idx.tolist() for idx in indices],
                        "version": meta.get("version", 0) + 1,
                        "base_hash": hashlib.sha256(previous.tobytes()).hexdigest()[:16],
                    }
                    with open(diff_path.replace(".npy", ".json"), "w") as f:
                        json.dump(sparse_data, f)
                    self._stats["diff_saved"] += 1
                    self._stats["bytes_diff_saved"] += len(json.dumps(sparse_data))
                    self._stats["bytes_full"] += current.nbytes
            except Exception as e:
                logger.warning("save_diff 操作失败: %s", e)
        np.save(full_path, current)
        with open(meta_path, "w") as f:
            json.dump({"version": int(time.time()), "shape": list(current.shape),
                        "hash": hashlib.sha256(current.tobytes()).hexdigest()[:16],
                        "dtype": str(current.dtype)}, f)
        return full_path

    def save_async(self, name: str, weights: np.ndarray) -> None:
        if not self.async_enabled:
            self.save_diff(name, weights)
            return
        if self._async_thread is None or not self._async_thread.is_alive():
            self._start_async_worker()
        self._async_queue.append((name, weights.copy(), time.time()))

    def _start_async_worker(self) -> None:
        self._async_running = True
        self._async_thread = threading.Thread(target=self._async_loop, daemon=True)
        self._async_thread.start()

    def _async_loop(self) -> None:
        while self._async_running:
            try:
                if self._async_queue:
                    name, weights, _ = self._async_queue.popleft()
                    self.save_diff(name, weights)
                else:
                    time.sleep(0.1)
            except Exception as e:
                logger.error("async save failed: %s", e)

    def load_mmap(self, name: str) -> Optional[np.ndarray]:
        path = os.path.join(self.storage_dir, f"{name}.npy")
        if not os.path.exists(path):
            return None
        try:
            arr = np.load(path, mmap_mode='r')
            self._mmap_cache[name] = arr
            self._stats["mmap_loaded"] += 1
            return arr
        except Exception:
            try:
                arr = np.load(path)
                self._mmap_cache[name] = arr
                return arr
            except Exception:
                return None

    def quantize(self, weights: np.ndarray) -> np.ndarray:
        if not self.quantize_to_int8 or weights.dtype != np.float32:
            return weights
        w_min, w_max = float(np.min(weights)), float(np.max(weights))
        if abs(w_max - w_min) < 1e-8:
            return weights
        scale = (w_max - w_min) / 255.0
        zero_point = int(round(-w_min / scale))
        quantized = np.clip(np.round(weights / scale) + zero_point, 0, 255).astype(np.uint8)
        self._stats["quantized"] += 1
        return {"data": quantized, "scale": scale, "zero_point": zero_point,
                "shape": weights.shape, "dtype": "uint8"}

    def dequantize(self, packed: Dict[str, Any]) -> np.ndarray:
        data = packed["data"]
        scale = packed["scale"]
        zero_point = packed["zero_point"]
        return ((data.astype(np.float32) - zero_point) * scale).reshape(packed["shape"])

    def get_stats(self) -> Dict[str, Any]:
        stats = dict(self._stats)
        if self._stats["bytes_full"] > 0:
            stats["compression_ratio"] = round(
                1.0 - self._stats["bytes_diff_saved"] / self._stats["bytes_full"], 3)
        stats["async_queue_size"] = len(self._async_queue)
        stats["mmap_cached"] = len(self._mmap_cache)
        return stats

    def cleanup(self) -> None:
        self._async_running = False
        self._mmap_cache.clear()
