# -*- coding: utf-8 -*-
"""时间-空间认知轴系统 — 为认知矩阵注入时序演化与空间关系感知

架构:
  TimeAxis          — 时序循环缓冲 + 衰减注意力 + 预测/回溯
  SpatialGrid       — 空间哈希网格 + 语义嵌入 + 邻域注意力
  EpisodicMemory    — 统一情景记忆 (tick, location, state, summary)
  SpatiotemporalCognitiveAxis — 统一入口, 桥接认知矩阵/内核/时钟
"""

import logging
import json
import os
import time
from common.L1_0_definitions.brand import get_logger
import threading
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule
from common.L5_0_core.path_canon import path_canon  # P382: 数据路径规范化
from ._types import TimeSlot, EpisodicRecord

logger = get_logger("spatiotemporal")


class TimeAxisSpatiotemporalAxis:
    """时序认知轴 — 循环缓冲区 + 指数衰减注意力 + 预测

    维对齐: 默认 state_dim=256, 与 CognitiveKernel.latent_dim 一致
    """

    def __init__(self, capacity: int = 100, state_dim: int = 256,
                  decay: float = 0.95):
        self._buffer: deque[TimeSlot] = deque(maxlen=capacity)
        self._decay = float(np.clip(decay, 0.0, 1.0))
        self._state_dim = state_dim
        self._current_tick: int = 0
        self._lock = threading.RLock()
        self._pushed_count: int = 0
        self._prediction_cache: Optional[np.ndarray] = None
        self._prediction_tick: int = -1

    @property
    def current_tick(self) -> int:
        return self._current_tick

    @property
    def buffer_len(self) -> int:
        return len(self._buffer)

    def push(self, state_vector: np.ndarray, label: str = "",
              metadata: Optional[Dict[str, Any]] = None) -> None:
        vec = np.asarray(state_vector, dtype=np.float32).ravel()
        if len(vec) != self._state_dim:
            vec = self._pad_or_truncate(vec)
        slot = TimeSlot(
            tick=self._current_tick,
            state_vector=vec,
            label=label,
            metadata=metadata or {},
        )
        with self._lock:
            self._buffer.append(slot)
            self._pushed_count += 1
            self._prediction_cache = None

    def advance(self, delta: int = 1) -> int:
        with self._lock:
            self._current_tick += delta
        return self._current_tick

    def set_tick(self, tick: int) -> None:
        with self._lock:
            self._current_tick = max(tick, self._current_tick)

    def get_weighted_history(self, window: int = 10) -> np.ndarray:
        if window <= 0:
            return np.zeros(self._state_dim, dtype=np.float32)
        with self._lock:
            if len(self._buffer) == 0:
                return np.zeros(self._state_dim, dtype=np.float32)
            recent_slots = list(self._buffer)[-window:]
        if not recent_slots:
            return np.zeros(self._state_dim, dtype=np.float32)
        n = len(recent_slots)
        weights = np.array([self._decay ** (n - 1 - i) for i in range(n)],
                           dtype=np.float32)
        weights /= weights.sum()
        states = np.array([s.state_vector for s in recent_slots], dtype=np.float32)
        return np.dot(weights, states)

    def get_slot(self, tick: int) -> Optional[TimeSlot]:
        with self._lock:
            for slot in self._buffer:
                if slot.tick == tick:
                    return slot
        return None

    def get_range(self, start_tick: int, end_tick: int) -> List[TimeSlot]:
        with self._lock:
            return [s for s in self._buffer if start_tick <= s.tick <= end_tick]

    def predict(self, steps_ahead: int = 1) -> np.ndarray:
        with self._lock:
            if len(self._buffer) < 2:
                return self._buffer[-1].state_vector.copy() if self._buffer else np.zeros(self._state_dim, dtype=np.float32)

            if self._prediction_tick == self._current_tick and self._prediction_cache is not None:
                return self._prediction_cache.copy()

            recent = list(self._buffer)[-min(20, len(self._buffer)):]
            vectors = np.array([s.state_vector for s in recent], dtype=np.float32)
            if len(vectors) >= 2:
                delta = vectors[-1] - vectors[-2]
                predicted = vectors[-1] + delta * steps_ahead
                predicted *= self._decay ** steps_ahead
            else:
                predicted = vectors[-1].copy()

            self._prediction_cache = predicted.astype(np.float32)
            self._prediction_tick = self._current_tick
            return self._prediction_cache.copy()

    def prediction_error(self, observed: np.ndarray) -> float:
        pred = self.predict(steps_ahead=1)
        obs = np.asarray(observed, dtype=np.float32).ravel()
        obs = self._pad_or_truncate(obs)
        return float(np.linalg.norm(pred - obs))

    def temporal_change_rate(self, window: int = 5) -> float:
        with self._lock:
            if len(self._buffer) < 2:
                return 0.0
            recent = list(self._buffer)[-min(window, len(self._buffer)):]
            vectors = np.array([s.state_vector for s in recent], dtype=np.float32)
            if len(vectors) < 2:
                return 0.0
            diffs = np.linalg.norm(np.diff(vectors, axis=0), axis=1)
            return float(np.mean(diffs))

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "current_tick": self._current_tick,
                "buffer_len": len(self._buffer),
                "pushed_count": self._pushed_count,
                "decay": self._decay,
                "state_dim": self._state_dim,
                "change_rate": self.temporal_change_rate(),
            }

    def _pad_or_truncate(self, vec: np.ndarray) -> np.ndarray:
        if len(vec) < self._state_dim:
            padded = np.zeros(self._state_dim, dtype=np.float32)
            padded[:len(vec)] = vec
            return padded
        return vec[:self._state_dim].copy().astype(np.float32)


class SpatialGridSpatiotemporalAxis:
    """空间认知轴 — 哈希网格 + 语义嵌入 + 邻域注意力

    维对齐: embed_dim 默认 64, 与 entity_dim/LateralConnectionMatrix 一致
    """

    def __init__(self, cell_size: float = 1.0, grid_size: int = 200,
                  embed_dim: int = 64, decay: float = 0.99):
        self._cell_size = float(max(cell_size, 0.01))
        self._grid_size = grid_size
        self._embed_dim = embed_dim
        self._decay = float(np.clip(decay, 0.0, 1.0))
        self._grid: Dict[Tuple[int, int], np.ndarray] = {}
        self._objects: Dict[Tuple[int, int], str] = {}
        self._semantic_labels: Dict[Tuple[int, int], str] = {}
        self._access_counts: Dict[Tuple[int, int], int] = {}
        self._lock = threading.RLock()
        self._total_sets: int = 0
        self._last_attention: Optional[np.ndarray] = None
        self._attention_cache_key: Optional[Tuple[int, int, int]] = None

    def _cell_key(self, x: float, y: float) -> Tuple[int, int]:
        return (int(x / self._cell_size), int(y / self._cell_size))

    def set_cell(self, x: float, y: float, embedding: np.ndarray,
                  label: str = "", object_id: str = "") -> None:
        key = self._cell_key(x, y)
        emb = np.asarray(embedding, dtype=np.float32).ravel()
        if len(emb) != self._embed_dim:
            emb = self._pad_or_truncate(emb)
        with self._lock:
            self._grid[key] = emb
            self._access_counts[key] = self._access_counts.get(key, 0) + 1
            self._total_sets += 1
            if label:
                self._semantic_labels[key] = label
            if object_id:
                self._objects[key] = object_id
            self._attention_cache_key = None

    def get_cell(self, x: float, y: float) -> Optional[np.ndarray]:
        key = self._cell_key(x, y)
        with self._lock:
            self._access_counts[key] = self._access_counts.get(key, 0) + 1
            return self._grid.get(key)

    def get_cell_label(self, x: float, y: float) -> str:
        key = self._cell_key(x, y)
        with self._lock:
            return self._semantic_labels.get(key, "")

    def spatial_attention(self, x: float, y: float, radius: int = 3
                           ) -> Optional[np.ndarray]:
        cx, cy = self._cell_key(x, y)
        cache_key = (cx, cy, radius)
        with self._lock:
            if cache_key == self._attention_cache_key and self._last_attention is not None:
                return self._last_attention.copy()

            vectors: List[np.ndarray] = []
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    neighbor = self._grid.get((cx + dx, cy + dy))
                    if neighbor is not None:
                        dist = np.sqrt(dx * dx + dy * dy)
                        weight = self._decay ** dist
                        vectors.append(neighbor * weight)

            if not vectors:
                self._attention_cache_key = cache_key
                self._last_attention = None
                return None

            result = np.sum(vectors, axis=0) / len(vectors)
            self._attention_cache_key = cache_key
            self._last_attention = result.copy()
            return result

    def spatial_entropy(self, x: float, y: float, radius: int = 5) -> float:
        vectors = self._collect_neighbors(x, y, radius)
        if len(vectors) < 2:
            return 0.0
        matrix = np.array(vectors, dtype=np.float32)
        mean_vec = np.mean(matrix, axis=0)
        std_vec = np.std(matrix, axis=0)
        norm_std = np.linalg.norm(std_vec)
        return float(norm_std / (np.linalg.norm(mean_vec) + 1e-8))

    def find_object(self, object_id: str) -> List[Tuple[float, float]]:
        results = []
        with self._lock:
            for (cx, cy), oid in self._objects.items():
                if oid == object_id:
                    results.append((cx * self._cell_size, cy * self._cell_size))
        return results

    def semantic_search(self, label: str) -> List[Tuple[float, float, str]]:
        results = []
        label_lower = label.strip().lower()
        with self._lock:
            for (cx, cy), lbl in self._semantic_labels.items():
                if label_lower in lbl.lower():
                    results.append((cx * self._cell_size, cy * self._cell_size, lbl))
        return results

    def apply_decay(self, rate: Optional[float] = None) -> int:
        decay_rate = rate if rate is not None else (1.0 - self._decay) * 0.1
        updated = 0
        with self._lock:
            keys = list(self._grid.keys())
            for key in keys:
                self._grid[key] = self._grid[key] * (1.0 - decay_rate)
                updated += 1
            self._attention_cache_key = None
        return updated

    def _collect_neighbors(self, x: float, y: float, radius: int
                            ) -> List[np.ndarray]:
        cx, cy = self._cell_key(x, y)
        with self._lock:
            return [self._grid[(cx + dx, cy + dy)]
                    for dx in range(-radius, radius + 1)
                    for dy in range(-radius, radius + 1)
                    if (cx + dx, cy + dy) in self._grid]

    def _pad_or_truncate(self, vec: np.ndarray) -> np.ndarray:
        if len(vec) < self._embed_dim:
            padded = np.zeros(self._embed_dim, dtype=np.float32)
            padded[:len(vec)] = vec
            return padded
        return vec[:self._embed_dim].copy().astype(np.float32)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total_cells = len(self._grid)
            hot_keys = sorted(
                self._access_counts.items(), key=lambda x: -x[1])[:5]
            return {
                "total_cells": total_cells,
                "cell_size": self._cell_size,
                "embed_dim": self._embed_dim,
                "decay": self._decay,
                "total_sets": self._total_sets,
                "objects": len(self._objects),
                "semantic_labels": len(self._semantic_labels),
                "hottest_cells": [(k, v) for k, v in hot_keys],
            }


class EpisodicMemory:
    """情景记忆 — 统一时空记录 + 条件检索

    存储 (tick, location, state_vector, event_summary) 四元组

    status: dormant/experimental — 本类内存缓冲路径既有 5 处实例化在跑；
    新增的 jsonl 持久化 API（``persist_path`` / ``save_to_jsonl`` /
    ``load_from_jsonl``）当前无生产调用方、无配置开关、无测试，未接训练
    白名单（P1041 §十 切片3）。显式传 ``persist_path`` 才启动重载；不传则
    行为与既有版本逐值一致。装配写入触发点与跨会话检索证据待后续切片补。
    """

    def __init__(self, capacity: int = 10000, state_dim: int = 256,
                 persist_path: Optional[str] = None):
        self._episodes: deque[EpisodicRecord] = deque(maxlen=capacity)
        self._state_dim = state_dim
        self._lock = threading.RLock()
        self._total_stored: int = 0
        self._index: Dict[str, List[int]] = {}
        self._rebuild_index_counter: int = 0
        # 可选 jsonl 持久化路径（None=不持久化，保持既有调用方签名兼容）；
        # 路径经 path_canon 规范化（P382），不硬编码绝对路径。
        self._persist_path: Optional[str] = (
            path_canon.canonicalize(persist_path) if persist_path else None
        )
        # 可选启动重载：显式传入 persist_path 时于构造末尾安全回读；
        # 全包 L8 软失败——任何异常都保留空内存状态，不向上抛。
        if self._persist_path is not None:
            try:
                self.load_from_jsonl()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("情景记忆启动重载失败(继续空缓冲): %s", e)

    def store(self, location: Optional[Tuple[float, float]],
              state_vector: Optional[np.ndarray],
              summary: str = "", event_type: str = "",
              energy: float = 0.0, attention: str = "",
              metadata: Optional[Dict[str, Any]] = None,
              tick: int = 0) -> EpisodicRecord:
        if state_vector is not None:
            state_vector = np.asarray(
                state_vector, dtype=np.float32).ravel()
            state_vector = state_vector[:self._state_dim]

        record = EpisodicRecord(
            tick=tick, location=location, state_vector=state_vector,
            event_summary=summary, event_type=event_type,
            energy=energy, attention_focus=attention,
            metadata=metadata or {},
        )
        with self._lock:
            self._episodes.append(record)
            self._total_stored += 1
            self._rebuild_index_counter += 1
            if self._rebuild_index_counter > 100:
                self._rebuild_event_index()
        return record

    def recall(self, start_tick: Optional[int] = None,
               end_tick: Optional[int] = None,
               location_bounds: Optional[Tuple[float, float, float, float]] = None,
               event_type: str = "",
               min_energy: float = 0.0,
               limit: int = 100) -> List[EpisodicRecord]:
        results: List[EpisodicRecord] = []
        with self._lock:
            for ep in self._episodes:
                if start_tick is not None and ep.tick < start_tick:
                    continue
                if end_tick is not None and ep.tick > end_tick:
                    continue
                if event_type and ep.event_type != event_type:
                    continue
                if ep.energy < min_energy:
                    continue
                if location_bounds and ep.location:
                    x_min, x_max, y_min, y_max = location_bounds
                    lx, ly = ep.location
                    if not (x_min <= lx <= x_max and y_min <= ly <= y_max):
                        continue
                results.append(ep)
                if len(results) >= limit:
                    break
        return results

    def recall_by_summary(self, keyword: str, limit: int = 50
                           ) -> List[EpisodicRecord]:
        keyword_lower = keyword.lower()
        results = []
        with self._lock:
            for ep in self._episodes:
                if keyword_lower in ep.event_summary.lower():
                    results.append(ep)
                if len(results) >= limit:
                    break
        return results

    def get_recent(self, n: int = 10) -> List[EpisodicRecord]:
        with self._lock:
            recent = list(self._episodes)[-n:]
        return list(recent)

    def get_high_energy(self, threshold: float = 0.5, limit: int = 50
                         ) -> List[EpisodicRecord]:
        results = []
        with self._lock:
            for ep in reversed(self._episodes):
                if ep.energy >= threshold:
                    results.append(ep)
                if len(results) >= limit:
                    break
        return results

    def get_by_type(self, event_type: str, limit: int = 100
                     ) -> List[EpisodicRecord]:
        return self.recall(event_type=event_type, limit=limit)

    def _rebuild_event_index(self) -> None:
        self._index = {}
        for i, ep in enumerate(self._episodes):
            if ep.event_type:
                self._index.setdefault(ep.event_type, []).append(i)
        self._rebuild_index_counter = 0

    # ── jsonl 持久化（纯 Python + numpy，不引入 torch，不挂训练 loop） ──

    def _resolve_persist_path(self, path: Optional[str]) -> Optional[str]:
        """解析持久化路径：显式参数优先，否则用 __init__ 配置；path_canon 规范化。"""
        raw = path if path is not None else self._persist_path
        if not raw:
            return None
        try:
            return path_canon.canonicalize(str(raw))
        except Exception:  # noqa: BLE001 — L8
            return str(raw)

    @staticmethod
    def _record_to_dict(record: EpisodicRecord) -> Dict[str, Any]:
        """EpisodicRecord → jsonl 可序列化 dict（np.ndarray → list）。"""
        location: Optional[List[float]] = None
        if record.location is not None:
            try:
                location = [float(record.location[0]),
                            float(record.location[1])]
            except (TypeError, IndexError, ValueError):
                location = None
        state_vector: Optional[List[float]] = None
        if record.state_vector is not None:
            state_vector = np.asarray(
                record.state_vector, dtype=np.float32).tolist()
        metadata = record.metadata
        return {
            "tick": int(record.tick),
            "timestamp": float(
                getattr(record, "timestamp", 0.0) or time.time()),
            "location": location,
            "state_vector": state_vector,
            "event_summary": record.event_summary,
            "event_type": record.event_type,
            "energy": float(record.energy),
            "attention_focus": record.attention_focus,
            "metadata": dict(metadata) if isinstance(metadata, dict) else {},
        }

    def _dict_to_record(self, data: Dict[str, Any]) -> Optional[EpisodicRecord]:
        """jsonl dict → EpisodicRecord；字段缺失/旧格式返回 None 由调用方跳过。"""
        if not isinstance(data, dict):
            return None
        location: Optional[Tuple[float, float]] = None
        loc = data.get("location")
        if isinstance(loc, (list, tuple)) and len(loc) >= 2:
            try:
                location = (float(loc[0]), float(loc[1]))
            except (TypeError, ValueError):
                location = None
        state_vector: Optional[np.ndarray] = None
        sv = data.get("state_vector")
        if isinstance(sv, (list, tuple)):
            vec = np.asarray(sv, dtype=np.float32).ravel()
            state_vector = vec[:self._state_dim] if vec.size else None
        try:
            tick = int(data.get("tick", 0))
            energy = float(data.get("energy", 0.0))
        except (TypeError, ValueError):
            tick, energy = 0, 0.0
        metadata = data.get("metadata")
        return EpisodicRecord(
            tick=tick,
            timestamp=float(data.get("timestamp") or time.time()),
            location=location,
            state_vector=state_vector,
            event_summary=str(data.get("event_summary", "") or ""),
            event_type=str(data.get("event_type", "") or ""),
            energy=energy,
            attention_focus=str(data.get("attention_focus", "") or ""),
            metadata=dict(metadata) if isinstance(metadata, dict) else {},
        )

    def save_to_jsonl(self, path: Optional[str] = None) -> int:
        """把当前情景记忆快照写入 jsonl（每条记录一行），返回写入条数。

        L8 软失败：目录创建/文件打开/序列化异常记 logger.warning，
        保留内存既有状态，不抛异常、不崩。
        """
        target = self._resolve_persist_path(path)
        if target is None:
            logger.warning("情景记忆落盘跳过: 未配置持久化路径")
            return 0
        with self._lock:
            records = list(self._episodes)
        try:
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(
                        self._record_to_dict(record),
                        ensure_ascii=False) + "\n")
            return len(records)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("情景记忆落盘失败(保留内存状态): %s", e)
            return 0

    def load_from_jsonl(self, path: Optional[str] = None) -> int:
        """从 jsonl 重载情景记忆，返回成功重载条数（合并追加到现有缓冲）。

        L8 软失败：文件不存在 / JSON 解码失败 / 字段缺失或旧格式 /
        读取序列化异常——坏行 continue 跳过，整体异常记 warning 并保留
        内存既有状态；重载后按 capacity 截断（deque maxlen 自动淘汰最旧）
        并重建事件索引。
        """
        target = self._resolve_persist_path(path)
        if target is None:
            logger.warning("情景记忆重载跳过: 未配置持久化路径")
            return 0
        if not os.path.exists(target):
            logger.warning("情景记忆文件不存在(保留当前缓冲): %s", target)
            return 0
        loaded: List[EpisodicRecord] = []
        try:
            with open(target, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        record = self._dict_to_record(data)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue  # 坏行 / 旧格式跳过
                    if record is not None:
                        loaded.append(record)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("情景记忆重载读取失败(保留内存既有状态): %s", e)
            return 0
        if not loaded:
            return 0
        with self._lock:
            for record in loaded:
                self._episodes.append(record)
            self._total_stored += len(loaded)
            self._rebuild_event_index()
        logger.info("情景记忆重载: %d 条 (缓冲 %d/%d)",
                    len(loaded), len(self._episodes),
                    self._episodes.maxlen)
        return len(loaded)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_stored": self._total_stored,
                "buffer_len": len(self._episodes),
                "capacity": self._episodes.maxlen,
                "state_dim": self._state_dim,
                "recent_10_summaries": [
                    e.event_summary[:60]
                    for e in list(self._episodes)[-10:]
                ],
            }


class SpatiotemporalCognitiveAxis(BaseModule):
    """时空认知轴系统 — 统一入口, 桥接现有认知模块

    三轴:
      time_axis   — 时序缓冲 + 衰减注意力 + 预测
      space_grid  — 空间网格 + 语义嵌入 + 邻域注意力
      epi_memory  — 情景记忆 (tick, location, state, summary)

    桥接:
      - bind_clock(ConsciousnessClock)   → 同步 tick
      - bind_kernel(CognitiveKernel)     → push state 快照
      - bind_matrix(MultimodalCognitiveMatrix) → 读当前矩阵信号
    """

    def __init__(self, time_capacity: int = 100, state_dim: int = 256,
                  cell_size: float = 1.0, grid_size: int = 200,
                  embed_dim: int = 64, time_decay: float = 0.95,
                  epi_capacity: int = 10000):
        super().__init__(name='SpatiotemporalCognitiveAxis')
        self.time_axis = TimeAxisSpatiotemporalAxis(
            capacity=time_capacity, state_dim=state_dim,
            decay=time_decay)
        self.space_grid = SpatialGridSpatiotemporalAxis(
            cell_size=cell_size, grid_size=grid_size,
            embed_dim=embed_dim)
        self.epi_memory = EpisodicMemory(
            capacity=epi_capacity, state_dim=state_dim)
        self._state_dim = state_dim
        self._clock: Optional[Any] = None
        self._kernel: Optional[Any] = None
        self._matrix: Optional[Any] = None
        self._lock = threading.RLock()
        self._cycle_count: int = 0

    def bind_clock(self, clock: Any) -> None:
        self._clock = clock

    def bind_kernel(self, kernel: Any) -> None:
        self._kernel = kernel

    def bind_matrix(self, matrix: Any) -> None:
        self._matrix = matrix

    def cycle(self, observation: Optional[np.ndarray] = None,
              location: Optional[Tuple[float, float]] = None,
              event_summary: str = "", event_type: str = "",
              spatial_label: str = "") -> Dict[str, Any]:
        with self._lock:
            self._cycle_count += 1

            current_state = self._capture_state()

            if observation is not None:
                obs_vec = np.asarray(observation, dtype=np.float32).ravel()
                obs_vec = obs_vec[:self._state_dim]
            else:
                obs_vec = current_state

            prediction_error = 0.0
            if self.time_axis.buffer_len > 0:
                prediction_error = self.time_axis.prediction_error(obs_vec)

            energy = 1.0 + prediction_error

            self.time_axis.advance()
            self.time_axis.push(obs_vec, label=event_summary,
                                metadata={"energy": energy, "event_type": event_type})

            spatial_attn = None
            if location is not None:
                x, y = location
                if spatial_label:
                    self.space_grid.set_cell(
                        x, y, obs_vec[:self.space_grid._embed_dim],
                        label=spatial_label)
                spatial_attn = self.space_grid.spatial_attention(x, y)

            ep_record = self.epi_memory.store(
                location=location, state_vector=current_state,
                summary=event_summary, event_type=event_type,
                energy=energy,
                tick=self.time_axis.current_tick,
                metadata={"prediction_error": prediction_error,
                          "spatial_entropy": self.space_grid.spatial_entropy(
                              location[0], location[1]) if location else 0.0})

            result = {
                "tick": self.time_axis.current_tick,
                "prediction_error": prediction_error,
                "energy": energy,
                "temporal_change": self.time_axis.temporal_change_rate(),
                "spatial_attention": spatial_attn,
                "episode_stored": ep_record.event_summary or event_type,
            }

            return result

    def recall(self, start_tick: Optional[int] = None,
               end_tick: Optional[int] = None,
               location_bounds: Optional[Tuple[float, float, float, float]] = None,
               event_type: str = "", keyword: str = "",
               limit: int = 50) -> List[Dict[str, Any]]:
        if keyword:
            records = self.epi_memory.recall_by_summary(keyword, limit)
        else:
            records = self.epi_memory.recall(
                start_tick=start_tick, end_tick=end_tick,
                location_bounds=location_bounds,
                event_type=event_type, limit=limit)
        return [{
            "tick": r.tick, "location": r.location,
            "summary": r.event_summary, "type": r.event_type,
            "energy": r.energy, "attention": r.attention_focus,
            "vector_norm": r.vector_norm,
        } for r in records]

    def predict_next_state(self, steps: int = 1) -> np.ndarray:
        return self.time_axis.predict(steps_ahead=steps)

    def spatial_query(self, x: float, y: float) -> Dict[str, Any]:
        emb = self.space_grid.get_cell(x, y)
        label = self.space_grid.get_cell_label(x, y)
        attn = self.space_grid.spatial_attention(x, y)
        return {
            "location": (x, y),
            "embedding": emb.tolist() if emb is not None else None,
            "semantic_label": label,
            "spatial_attention": attn.tolist() if attn is not None else None,
        }

    def get_temporal_context(self, window: int = 10) -> np.ndarray:
        return self.time_axis.get_weighted_history(window=window)

    def _capture_state(self) -> np.ndarray:
        if self._kernel is not None:
            try:
                st = self._kernel.state
                vec = np.concatenate([
                    st.cognitive_matrix.ravel() if st.cognitive_matrix is not None else np.zeros(self._state_dim // 2, dtype=np.float32),
                    st.world_state.ravel() if st.world_state is not None else np.zeros(self._state_dim // 2, dtype=np.float32),
                ])[:self._state_dim]
                return vec.astype(np.float32)
            except Exception:
                import traceback; import logging
                get_logger("spatiotemporal_axis").debug('skip: %s', traceback.format_exc()[-120:])
        if self._matrix is not None:
            try:
                current = self._matrix.get_current_state()
                return np.asarray(current, dtype=np.float32).ravel()[:self._state_dim]
            except Exception:
                import traceback; import logging
                get_logger("spatiotemporal_axis").debug('skip: %s', traceback.format_exc()[-120:])
        return np.zeros(self._state_dim, dtype=np.float32)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "cycle_count": self._cycle_count,
            "state_dim": self._state_dim,
            "time_axis": self.time_axis.get_stats(),
            "space_grid": self.space_grid.get_stats(),
            "episodic_memory": self.epi_memory.get_stats(),
            "bindings": {
                "clock": self._clock is not None,
                "kernel": self._kernel is not None,
                "matrix": self._matrix is not None,
            },
        }


def demo_spatiotemporal():
    print("=" * 60)
    print("  🧭 天道系统 - 时间-空间认知轴演示")
    print("=" * 60)

    axis = SpatiotemporalCognitiveAxis(
        time_capacity=50, state_dim=128, cell_size=1.0,
        embed_dim=32, time_decay=0.95)

    print("\n⏱️  时间轴: 模拟连续状态演化")
    print("-" * 40)
    for i in range(20):
        state = np.sin(np.linspace(0, i * 0.3, 128)) + np.random.randn(128) * 0.05
        r = axis.cycle(observation=state.astype(np.float32),
                        event_summary=f"step_{i}",
                        event_type="simulation")
        if i % 5 == 4:
            print(f"  tick={r['tick']:3d} | pred_err={r['prediction_error']:.4f} "
                  f"| energy={r['energy']:.4f} | change={r['temporal_change']:.4f}")

    print("\n🌐 空间轴: 地图语义标注")
    print("-" * 40)
    locations = [
        (0.0, 0.0, "厨房"), (2.0, 0.0, "客厅"),
        (0.0, 2.0, "卧室"), (2.0, 2.0, "书房"),
        (4.0, 0.0, "餐厅"), (4.0, 2.0, "阳台"),
    ]
    for x, y, label in locations:
        emb = (np.sin(x * 0.5) + np.cos(y * 0.5)) * np.ones(32, dtype=np.float32)
        axis.space_grid.set_cell(x, y, emb, label=label)

    check_points = [(1.0, 1.0), (3.0, 0.0), (4.0, 1.0)]
    for x, y in check_points:
        q = axis.spatial_query(x, y)
        print(f"  位置({x:.0f},{y:.0f}): label={q['semantic_label']}, "
              f"attn={'yes' if q['spatial_attention'] else 'no'}")

    print(f"\n  空间熵@(1,1): {axis.space_grid.spatial_entropy(1.0, 1.0):.4f}")

    print("\n📖 情景记忆: 检索")
    print("-" * 40)
    recent = axis.epi_memory.get_recent(3)
    for r in recent:
        print(f"  tick={r.tick:3d} | summary='{r.event_summary}' | energy={r.energy:.3f}")

    print("\n📊 统计:")
    stats = axis.get_stats()
    for k, v in stats.items():
        if isinstance(v, dict):
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {v}")

    print("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_spatiotemporal()
