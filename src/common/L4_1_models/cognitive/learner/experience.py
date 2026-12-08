"""
体验学习编排器 — 区分"阅读式学习"与"体验式学习"

批次数据 = 统计共现 → 静态概念基座
实时交互 = 时序因果链 + 感官印记 + 习惯化曲线

核心组件:
  ExperienceMode               — BATCH_READING / REALTIME_EXPERIENCE / HYBRID
  ExperienceTrace              — 单次体验记录（时间戳、tick、模式、来源、行动、结果）
  HabituationCurve             — 重复概念的"新鲜感衰减曲线"
  NoveltyDecayTracker          — EMA频率追踪 + 习惯化计算
  TemporalCausalChain          — 有序体验缓冲区 + 因果链推断
  SelfEnvironmentBoundary      — "我/非我"边界追踪
  ExperienceLearningOrchestrator — 统一编排以上全部
"""


import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.experience_types import (
    ExperienceMode,
    CausalLinkType,
    CausalEdge,
)


@dataclass
class ExperienceTrace:
    trace_id: str
    tick: int
    timestamp: float
    mode: ExperienceMode
    source: str
    observation: np.ndarray
    action: Optional[np.ndarray] = None
    result: Optional[np.ndarray] = None
    concept_labels: List[str] = field(default_factory=list)
    novelty_score: float = 0.0
    surprise_level: float = 0.0
    energy_delta: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "tick": self.tick,
            "timestamp": self.timestamp,
            "mode": self.mode.value,
            "source": self.source,
            "concept_labels": self.concept_labels,
            "novelty_score": self.novelty_score,
            "surprise_level": self.surprise_level,
            "energy_delta": self.energy_delta,
            "has_action": self.action is not None,
            "has_result": self.result is not None,
        }


@dataclass
class HabituationCurve:
    concept: str
    total_exposures: int = 0
    recent_exposures: Deque[float] = field(default_factory=lambda: deque(maxlen=100))
    novelty_current: float = 1.0
    half_life_exposures: float = 20.0
    batch_exposures: int = 0
    realtime_exposures: int = 0

    def record_exposure(self, tick: int, mode: ExperienceMode) -> float:
        self.total_exposures += 1
        if mode == ExperienceMode.BATCH_READING:
            self.batch_exposures += 1
        else:
            self.realtime_exposures += 1
        self.recent_exposures.append(float(tick))
        effective_n = self.batch_exposures * 0.3 + self.realtime_exposures
        self.novelty_current = np.exp(-effective_n / self.half_life_exposures)
        return self.novelty_current

    def get_recent_frequency(self, window_ticks: int = 100) -> float:
        if not self.recent_exposures:
            return 0.0
        now = self.recent_exposures[-1]
        count = sum(1 for t in self.recent_exposures if now - t <= window_ticks)
        return count / max(window_ticks, 1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concept": self.concept,
            "total_exposures": self.total_exposures,
            "batch_exposures": self.batch_exposures,
            "realtime_exposures": self.realtime_exposures,
            "novelty_current": round(self.novelty_current, 4),
            "half_life_exposures": self.half_life_exposures,
        }


class NoveltyDecayTracker(BaseModule):
    """EMA频率追踪 + 习惯化计算 — '第一次'vs'第一百次'"""

    def __init__(self, default_half_life: float = 20.0):
        self._curves: Dict[str, HabituationCurve] = {}
        self.default_half_life = default_half_life
        self._ema_cache: Dict[str, float] = {}
        self._ema_alpha: float = 0.05

    def record(self, concept: str, tick: int, mode: ExperienceMode) -> float:
        if concept not in self._curves:
            self._curves[concept] = HabituationCurve(
                concept=concept, half_life_exposures=self.default_half_life)
        novelty = self._curves[concept].record_exposure(tick, mode)
        if concept not in self._ema_cache:
            self._ema_cache[concept] = 0.0
        self._ema_cache[concept] = (
            self._ema_alpha * 1.0 + (1 - self._ema_alpha) * self._ema_cache[concept]
        )
        return novelty

    def get_novelty(self, concept: str) -> float:
        curve = self._curves.get(concept)
        if curve is None:
            return 1.0
        return curve.novelty_current

    def get_ema_frequency(self, concept: str) -> float:
        return self._ema_cache.get(concept, 0.0)

    def is_habituated(self, concept: str, threshold: float = 0.1) -> bool:
        return self.get_novelty(concept) < threshold

    def get_all_curves(self) -> Dict[str, Dict[str, Any]]:
        return {k: v.to_dict() for k, v in self._curves.items()}

    def get_top_novel(self, n: int = 5) -> List[Tuple[str, float]]:
        scored = [(c, self.get_novelty(c)) for c in self._curves]
        scored.sort(key=lambda x: -x[1])
        return scored[:n]


class TemporalCausalChain(BaseModule):
    """有序体验缓冲区 + 因果链推断"""

    def __init__(self, max_length: int = 1000):
        self._buffer: Deque[ExperienceTrace] = deque(maxlen=max_length)
        self._causal_edges: Dict[Tuple[str, str], CausalEdge] = {}
        self._sequence_count: int = 0

    def append(self, trace: ExperienceTrace) -> None:
        if len(self._buffer) >= 1:
            prev = self._buffer[-1]
            self._infer_causal_link(prev, trace)
        self._buffer.append(trace)
        self._sequence_count += 1

    def _infer_causal_link(
        self, prev: ExperienceTrace, curr: ExperienceTrace
    ) -> None:
        prev_concepts = prev.concept_labels or ["unknown"]
        curr_concepts = curr.concept_labels or ["unknown"]
        for src in prev_concepts:
            for tgt in curr_concepts:
                if src == tgt:
                    continue
                key = (src, tgt)
                if key not in self._causal_edges:
                    self._causal_edges[key] = CausalEdge(
                        source_concept=src, target_concept=tgt,
                        link_type=CausalLinkType.TEMPORAL,
                        first_tick=curr.tick, last_tick=curr.tick)
                edge = self._causal_edges[key]
                edge.occurrences += 1
                edge.last_tick = curr.tick
                edge.strength = min(1.0, edge.occurrences / 5.0)

    def add_action_result_link(
        self, action_label: str, result_label: str, tick: int
    ) -> None:
        key = (action_label, result_label)
        if key not in self._causal_edges:
            self._causal_edges[key] = CausalEdge(
                source_concept=action_label, target_concept=result_label,
                link_type=CausalLinkType.ACTION_RESULT,
                first_tick=tick, last_tick=tick)
        edge = self._causal_edges[key]
        edge.occurrences += 1
        edge.last_tick = tick
        edge.strength = min(1.0, edge.occurrences / 5.0)

    def get_causal_chain(
        self, concept: str, min_strength: float = 0.2, max_depth: int = 3
    ) -> List[Dict[str, Any]]:
        visited: set = set()
        result: List[Dict[str, Any]] = []
        queue: deque = deque([(concept, 0)])
        while queue:
            current, depth = queue.popleft()
            if depth >= max_depth or current in visited:
                continue
            visited.add(current)
            for (src, tgt), edge in self._causal_edges.items():
                if src == current and edge.strength >= min_strength:
                    result.append({
                        "from": src, "to": tgt,
                        "type": edge.link_type.value,
                        "strength": round(edge.strength, 3),
                        "occurrences": edge.occurrences,
                        "depth": depth,
                    })
                    queue.append((tgt, depth + 1))
        return result

    def get_recent_traces(self, n: int = 10) -> List[Dict[str, Any]]:
        traces = list(self._buffer)[-n:]
        return [t.to_dict() for t in traces]

    def get_sequence_length(self) -> int:
        return self._sequence_count

    def get_all_causal_edges(self) -> List[Dict[str, Any]]:
        return [
            {
                "from": e.source_concept, "to": e.target_concept,
                "type": e.link_type.value, "strength": round(e.strength, 3),
                "occurrences": e.occurrences,
            }
            for e in self._causal_edges.values()
        ]


class SelfEnvironmentBoundary(BaseModule):
    """'我/非我'边界追踪 — 从行动-观察区分中涌现自我感"""

    def __init__(self):
        self._self_actions: Dict[str, int] = defaultdict(int)
        self._external_events: Dict[str, int] = defaultdict(int)
        self._boundary_confidence: float = 0.0
        self._self_signature: Optional[np.ndarray] = None
        self._signature_dim: int = 64

    def record_action(self, action_label: str) -> None:
        self._self_actions[action_label] += 1

    def record_external(self, event_label: str) -> None:
        self._external_events[event_label] += 1

    def update_boundary(
        self, observation: np.ndarray, action: Optional[np.ndarray] = None
    ) -> float:
        obs_vec = observation.flatten()[:self._signature_dim]
        obs_vec = obs_vec / (np.linalg.norm(obs_vec) + 1e-8)
        if self._self_signature is None:
            self._self_signature = np.zeros(self._signature_dim)
        if action is not None:
            act_vec = action.flatten()
            act_len = min(len(act_vec), self._signature_dim)
            aligned = np.zeros(self._signature_dim)
            aligned[:act_len] = act_vec[:act_len]
            aligned = aligned / (np.linalg.norm(aligned) + 1e-8)
            self._self_signature = 0.9 * self._self_signature + 0.1 * aligned
            similarity = float(np.dot(aligned, self._self_signature))
            self._boundary_confidence = (
                0.95 * self._boundary_confidence + 0.05 * similarity
            )
        return self._boundary_confidence

    def is_self_caused(self, event_label: str) -> float:
        sum(self._self_actions.values()) or 1
        action_count = self._self_actions.get(event_label, 0)
        external_count = self._external_events.get(event_label, 0)
        if action_count + external_count == 0:
            return 0.0
        return action_count / (action_count + external_count)

    def get_boundary_strength(self) -> float:
        return min(1.0, max(0.0, self._boundary_confidence))

    def get_self_concepts(self) -> List[str]:
        threshold = 3
        return [k for k, v in self._self_actions.items() if v >= threshold]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "boundary_strength": round(self._boundary_confidence, 4),
            "self_actions_count": sum(self._self_actions.values()),
            "external_events_count": sum(self._external_events.values()),
            "self_concepts": self.get_self_concepts(),
        }


class ExperienceLearningOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。ExperienceLearningOrchestrator是体验学习编排器，统一批次注入与实时交互两种学习模式，支持HYBRID/BATCH/REALTIME模式切换。)

    体验学习编排器 — 统一批次注入与实时交互两种学习模式"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.mode: ExperienceMode = ExperienceMode.HYBRID
        self._tick: int = 0

        self.novelty_tracker = NoveltyDecayTracker(
            default_half_life=self.config.get("novelty_half_life", 20.0))
        self.causal_chain = TemporalCausalChain(
            max_length=self.config.get("causal_buffer_size", 1000))
        self.self_boundary = SelfEnvironmentBoundary()

        self._batch_statistics: Dict[str, Dict[str, float]] = {}
        self._realtime_statistics: Dict[str, Dict[str, float]] = {}
        self._trace_counter: int = 0

        self._batch_tick_offset: int = 0

        self.surprise_threshold: float = self.config.get("surprise_threshold", 0.5)
        self.action_weight: float = self.config.get("action_weight", 1.5)

        logger.info(
            "体验学习编排器初始化完成 mode=%s", self.mode.value)

    def set_mode(self, mode: ExperienceMode) -> None:
        self.mode = mode
        logger.info("学习模式切换: %s", mode.value)

    def ingest_batch(
        self,
        data: np.ndarray,
        concept_labels: Optional[List[str]] = None,
        source: str = "dataset",
    ) -> List[ExperienceTrace]:
        """批次注入 — 统计聚合式学习"""
        traces: List[ExperienceTrace] = []
        labels = concept_labels or ["batch_concept"]
        for i, sample in enumerate(data):
            label = labels[i % len(labels)]
            self._trace_counter += 1
            obs = sample.flatten()
            novelty = self.novelty_tracker.record(
                label, self._batch_tick_offset, ExperienceMode.BATCH_READING)
            trace = ExperienceTrace(
                trace_id=f"batch_{self._trace_counter:06d}",
                tick=self._batch_tick_offset,
                timestamp=time.time(),
                mode=ExperienceMode.BATCH_READING,
                source=source,
                observation=obs,
                concept_labels=[label],
                novelty_score=novelty,
                surprise_level=0.0,
            )
            traces.append(trace)
            self._update_batch_stats(label, obs)

        self._batch_tick_offset += len(data)
        return traces

    def ingest_experience(
        self,
        observation: np.ndarray,
        concept_labels: Optional[List[str]] = None,
        action: Optional[np.ndarray] = None,
        action_label: Optional[str] = None,
        result: Optional[np.ndarray] = None,
        result_label: Optional[str] = None,
        source: str = "environment",
    ) -> ExperienceTrace:
        """实时交互注入 — 时序因果式学习"""
        self._tick += 1
        self._trace_counter += 1
        labels = concept_labels or ["experience_concept"]

        novelty_scores = []
        for lbl in labels:
            n = self.novelty_tracker.record(
                lbl, self._tick, ExperienceMode.REALTIME_EXPERIENCE)
            novelty_scores.append(n)
        avg_novelty = float(np.mean(novelty_scores)) if novelty_scores else 1.0

        surprise = self._compute_surprise(observation, labels[0])

        trace = ExperienceTrace(
            trace_id=f"exp_{self._trace_counter:06d}",
            tick=self._tick,
            timestamp=time.time(),
            mode=ExperienceMode.REALTIME_EXPERIENCE,
            source=source,
            observation=observation.flatten(),
            action=action.flatten() if action is not None else None,
            result=result.flatten() if result is not None else None,
            concept_labels=labels,
            novelty_score=avg_novelty,
            surprise_level=surprise,
            energy_delta=self.action_weight if action is not None else 0.0,
        )

        self.causal_chain.append(trace)
        self.self_boundary.update_boundary(observation, action)

        if action_label:
            self.self_boundary.record_action(action_label)
        else:
            for lbl in labels:
                self.self_boundary.record_external(lbl)

        if action_label and result_label:
            self.causal_chain.add_action_result_link(
                action_label, result_label, self._tick)

        self._update_realtime_stats(labels[0], observation.flatten())
        return trace

    def _compute_surprise(self, observation: np.ndarray, concept: str) -> float:
        stats = self._realtime_statistics.get(concept)
        if stats is None:
            return 1.0
        obs_vec = observation.flatten()[:64]
        mean = np.array(stats.get("mean", [0.0] * 64))[:64]
        std = np.array(stats.get("std", [1.0] * 64))[:64]
        std = np.where(std < 1e-6, 1e-6, std)
        z_scores = np.abs((obs_vec - mean) / std)
        return float(np.clip(np.mean(z_scores) / 3.0, 0.0, 1.0))

    def _update_batch_stats(self, concept: str, vector: np.ndarray) -> None:
        if concept not in self._batch_statistics:
            self._batch_statistics[concept] = {
                "count": 0, "sum": 0.0, "sum_sq": 0.0, "mean": [], "std": []}
        s = self._batch_statistics[concept]
        s["count"] += 1
        vec = vector.flatten()[:64]
        for i, v in enumerate(vec):
            while len(s.get("mean", [])) <= i:
                s.setdefault("mean", []).append(0.0)
                s.setdefault("std", []).append(1.0)
            old_mean = s["mean"][i]
            s["mean"][i] = old_mean + (v - old_mean) / s["count"]
            old_std = s["std"][i]
            s["std"][i] = np.sqrt(
                ((s["count"] - 1) * old_std ** 2 + (v - old_mean) * (v - s["mean"][i]))
                / max(s["count"], 1))

    _update_realtime_stats = _update_batch_stats

    def get_learning_state(self) -> Dict[str, Any]:
        return {
            "mode": self.mode.value,
            "tick": self._tick,
            "batch_tick_offset": self._batch_tick_offset,
            "total_traces": self._trace_counter,
            "causal_sequence_length": self.causal_chain.get_sequence_length(),
            "novelty": {
                "total_concepts": len(self.novelty_tracker._curves),
                "top_novel": self.novelty_tracker.get_top_novel(5),
            },
            "self_model": self.self_boundary.to_dict(),
        }

    def get_causal_chains(self, concept: str) -> List[Dict[str, Any]]:
        return self.causal_chain.get_causal_chain(concept)

    def get_batch_vs_realtime_stats(self) -> Dict[str, Any]:
        batch_habits = sum(
            1 for c in self.novelty_tracker._curves.values()
            if c.batch_exposures > 0 and c.realtime_exposures == 0)
        realtime_habits = sum(
            1 for c in self.novelty_tracker._curves.values()
            if c.realtime_exposures > 0)
        both_habits = sum(
            1 for c in self.novelty_tracker._curves.values()
            if c.batch_exposures > 0 and c.realtime_exposures > 0)
        batch_only_novelty = []
        realtime_novelty = []
        for c in self.novelty_tracker._curves.values():
            if c.batch_exposures > 0 and c.realtime_exposures == 0:
                batch_only_novelty.append((c.concept, c.novelty_current))
            elif c.realtime_exposures > 0:
                realtime_novelty.append((c.concept, c.novelty_current))
        return {
            "batch_only_concepts": batch_habits,
            "realtime_concepts": realtime_habits,
            "both_modes_concepts": both_habits,
            "batch_only_avg_novelty": (
                float(np.mean([n for _, n in batch_only_novelty]))
                if batch_only_novelty else 1.0),
            "realtime_avg_novelty": (
                float(np.mean([n for _, n in realtime_novelty]))
                if realtime_novelty else 1.0),
        }

    def suggest_exploration_targets(self, n: int = 3) -> List[Dict[str, Any]]:
        batch_only = [
            (c.concept, c.novelty_current, c.batch_exposures)
            for c in self.novelty_tracker._curves.values()
            if c.realtime_exposures == 0 and c.batch_exposures > 0]
        batch_only.sort(key=lambda x: -x[1])
        return [
            {
                "concept": c, "batch_novelty": round(n, 4),
                "batch_exposures": e,
                "reason": "只通过批数据'读到'过，尚未'体验'过",
            }
            for c, n, e in batch_only[:n]
        ]

    def get_status_report(self) -> Dict[str, Any]:
        return {
            **self.get_learning_state(),
            "batch_vs_realtime": self.get_batch_vs_realtime_stats(),
            "recent_traces": self.causal_chain.get_recent_traces(5),
            "exploration_suggestions": self.suggest_exploration_targets(3),
        }
