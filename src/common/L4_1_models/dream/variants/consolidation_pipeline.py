from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from ._types import DreamPhase, MemoryCandidate, PhaseSignal

logger = logging.getLogger(__name__)


_DEFAULT_SIGNAL_WEIGHTS: Dict[str, float] = {
    "relevance": 0.30,
    "frequency": 0.24,
    "query_diversity": 0.15,
    "recency": 0.15,
    "consolidation": 0.10,
    "conceptual_richness": 0.06,
}

_DEFAULT_THRESHOLDS: Dict[str, float] = {
    "min_score": 0.80,
    "min_recall_count": 3,
    "min_unique_queries": 3,
    "phase_boost_multiplier": 0.15,
    "jaccard_dedup_threshold": 0.9,
    "max_candidates_per_cycle": 200,
}


def _jaccard_similarity(a: str, b: str) -> float:
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _concept_density(tags: List[str], content: str) -> float:
    if not tags:
        return 0.0
    content_lower = content.lower()
    hits = sum(1 for t in tags if t.lower() in content_lower)
    return min(1.0, hits / max(len(content.split()), 1) * 10)


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    if vec_a is None or vec_b is None:
        return 0.0
    norm = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    return float(np.dot(vec_a, vec_b) / norm) if norm > 0 else 0.0


class DreamConsolidationPipeline(BaseModule):

    def __init__(self, signal_weights: Dict[str, float] = None,
                   thresholds: Dict[str, float] = None,
                   lookback_days: int = 7,
                   max_candidates: int = 200,
                   dream_topology: Any = None,
                   consciousness_clock: Any = None):
        self.signal_weights = signal_weights or dict(_DEFAULT_SIGNAL_WEIGHTS)
        self.thresholds = thresholds or dict(_DEFAULT_THRESHOLDS)
        self.lookback_days = lookback_days
        self.max_candidates = max_candidates

        self._dream_topology = dream_topology
        self._consciousness_clock = consciousness_clock

        self._short_term_memory: Dict[str, MemoryCandidate] = {}
        self._long_term_memory: Dict[str, MemoryCandidate] = {}
        self._phase_signals: List[PhaseSignal] = []
        self._scan_count = 0
        self._current_phase: DreamPhase = DreamPhase.LIGHT
        self._light_cache: List[MemoryCandidate] = []
        self._rem_cache: List[MemoryCandidate] = []
        self._promotion_history: List[Dict] = []

    def _compute_relevance(self, candidate: MemoryCandidate) -> float:
        return min(1.0, candidate.recall_quality * 1.2)

    def _compute_frequency(self, candidate: MemoryCandidate) -> float:
        return min(1.0, candidate.recall_count / 10.0)

    def _compute_query_diversity(self, candidate: MemoryCandidate) -> float:
        return min(1.0, candidate.unique_queries / 5.0)

    def _compute_recency(self, candidate: MemoryCandidate) -> float:
        now = time.time()
        age_hours = max(1, (now - candidate.last_seen) / 3600.0)
        return max(0.1, 1.0 - age_hours / (self.lookback_days * 24))

    def _compute_consolidation(self, candidate: MemoryCandidate) -> float:
        return min(1.0, candidate.multi_day_count / self.lookback_days)

    def _compute_conceptual_richness(self, candidate: MemoryCandidate) -> float:
        return candidate.concept_density

    def compute_deep_score(self, candidate: MemoryCandidate) -> float:
        w = self.signal_weights

        signals = {
            "relevance": self._compute_relevance(candidate),
            "frequency": self._compute_frequency(candidate),
            "query_diversity": self._compute_query_diversity(candidate),
            "recency": self._compute_recency(candidate),
            "consolidation": self._compute_consolidation(candidate),
            "conceptual_richness": self._compute_conceptual_richness(candidate),
        }

        base_score = sum(
            signals[key] * w[key] for key in w if key in signals
        ) / sum(w.values())

        phase_boost = (
            candidate.light_signal + candidate.rem_signal
        ) * self.thresholds["phase_boost_multiplier"]

        final_score = min(1.0, base_score + phase_boost)
        candidate.deep_score = final_score
        candidate.final_score = final_score
        candidate.phases["deep"] = final_score

        return final_score

    def should_promote(self, candidate: MemoryCandidate) -> bool:
        if candidate.final_score < self.thresholds["min_score"]:
            return False
        if candidate.recall_count < self.thresholds["min_recall_count"]:
            return False
        if candidate.unique_queries < self.thresholds["min_unique_queries"]:
            return False
        return True

    def light_phase(self, recent_entries: List[Dict[str, Any]]) -> PhaseSignal:
        self._current_phase = DreamPhase.LIGHT
        t0 = time.time()

        dedup_threshold = self.thresholds["jaccard_dedup_threshold"]
        processed = 0
        deduped = 0

        candidates: List[MemoryCandidate] = []

        for entry in recent_entries[:self.max_candidates]:
            content = entry.get("content", entry.get("text", ""))
            if not content:
                continue

            cid = hashlib.md5(
                f"{content[:200]}_{entry.get('source', '')}".encode(),
            ).hexdigest()[:16]

            if cid in self._short_term_memory:
                existing = self._short_term_memory[cid]
                existing.recall_count += 1
                existing.last_seen = entry.get("timestamp", time.time())
                candidates.append(existing)
            else:
                dupe = False
                for existing in candidates:
                    if _jaccard_similarity(content, existing.content) >= dedup_threshold:
                        existing.recall_count += 1
                        existing.unique_queries += 1
                        deduped += 1
                        dupe = True
                        break
                    if _jaccard_similarity(content, existing.content) >= dedup_threshold * 0.8:
                        for prev in self._short_term_memory.values():
                            if _jaccard_similarity(content, prev.content) >= dedup_threshold:
                                prev.recall_count += 1
                                deduped += 1
                                dupe = True
                                break
                        if not dupe:
                            for prev in candidates:
                                if prev.candidate_id == existing.candidate_id:
                                    continue
                                if _jaccard_similarity(content, prev.content) >= dedup_threshold * 0.6:
                                    existing.recall_count += 1
                                    deduped += 1
                                    dupe = True
                                    break

                if not dupe:
                    tags = entry.get("tags", [])
                    if not tags and "tags" not in entry:
                        tags = list(set(w.lower() for w in content.split()[:10]))
                    new_candidate = MemoryCandidate(
                        candidate_id=cid, content=content,
                        source=entry.get("source", "unknown"),
                        tags=list(tags),
                        recall_count=1, recall_quality=entry.get("quality", 0.5),
                        unique_queries=1,
                        first_seen=entry.get("timestamp", t0),
                        last_seen=entry.get("timestamp", t0),
                        multi_day_count=1,
                        concept_density=_concept_density(tags, content),
                    )
                    self._short_term_memory[cid] = new_candidate
                    candidates.append(new_candidate)
            processed += 1

        for c in candidates:
            c.light_signal = min(1.0, c.recall_count / max(1, self.lookback_days))
            c.phases["light"] = c.light_signal

        signal = PhaseSignal(
            phase=DreamPhase.LIGHT, timestamp=t0,
            candidates_processed=processed,
            de_duplicated=deduped,
            signal_boost=sum(c.light_signal for c in candidates) / max(1, len(candidates)),
        )

        self._light_cache = candidates
        self._phase_signals.append(signal)
        logger.info("梦境 Light: %d candidates, %d deduped", processed, deduped)

        return signal

    def rem_phase(self, recall_entries: List[Dict[str, Any]] = None) -> PhaseSignal:
        self._current_phase = DreamPhase.REM
        t0 = time.time()

        candidates = self._light_cache.copy()
        if not candidates and self._short_term_memory:
            candidates = list(self._short_term_memory.values())[-self.max_candidates:]

        tag_frequency: Dict[str, int] = {}
        for c in candidates:
            for tag in c.tags:
                tag_frequency[tag.lower()] = tag_frequency.get(tag.lower(), 0) + 1

        sorted_tags = sorted(tag_frequency.items(), key=lambda x: x[1], reverse=True)
        themes = [t[0] for t in sorted_tags[:10] if t[1] >= 2]

        theme_count = 0
        for c in candidates:
            matching_themes = sum(1 for t in themes if t in c.content.lower())
            if matching_themes >= 2:
                rem_boost = 0.1 + 0.05 * matching_themes
                c.rem_signal = min(1.0, rem_boost + c.light_signal * 0.3)
                c.phases["rem"] = c.rem_signal
                theme_count += 1
            else:
                c.rem_signal = c.light_signal * 0.5
                c.phases["rem"] = c.rem_signal

        signal = PhaseSignal(
            phase=DreamPhase.REM, timestamp=t0,
            candidates_processed=len(candidates),
            theme_extracted=len(themes),
            signal_boost=(
                sum(c.rem_signal for c in candidates) / max(1, len(candidates))
            ),
            metadata={"themes": themes},
        )

        self._rem_cache = candidates
        self._phase_signals.append(signal)
        logger.info("梦境 REM: %d candidates, %d themes, %d theme-boosted",
                      len(candidates), len(themes), theme_count)

        return signal

    def deep_phase(self) -> PhaseSignal:
        self._current_phase = DreamPhase.DEEP
        t0 = time.time()

        candidates = self._rem_cache.copy()
        scored_count = 0
        promoted_count = 0

        for c in candidates:
            self.compute_deep_score(c)
            scored_count += 1

            if self.should_promote(c):
                self._long_term_memory[c.candidate_id] = c
                c.promoted = True
                promoted_count += 1
                self._promotion_history.append(c.to_dict())

        signal = PhaseSignal(
            phase=DreamPhase.DEEP, timestamp=t0,
            candidates_processed=scored_count,
            candidates_promoted=promoted_count,
            signal_boost=(
                sum(c.final_score for c in candidates) / max(1, len(candidates))
            ),
        )

        self._phase_signals.append(signal)
        logger.info("梦境 Deep: %d scored, %d promoted to LTM",
                      scored_count, promoted_count)

        return signal

    def run_full_consolidation(self, recent_entries: List[Dict[str, Any]],
                                 recall_entries: List[Dict[str, Any]] = None
                                 ) -> Dict[str, Any]:
        self._scan_count += 1
        t0 = time.time()

        light = self.light_phase(recent_entries)
        rem = self.rem_phase(recall_entries)
        deep = self.deep_phase()

        return {
            "scan_id": self._scan_count,
            "phases": {
                "light": light.to_dict(),
                "rem": rem.to_dict(),
                "deep": deep.to_dict(),
            },
            "stats": {
                "short_term_size": len(self._short_term_memory),
                "long_term_size": len(self._long_term_memory),
                "promoted_this_cycle": deep.candidates_promoted,
                "total_promoted": len(self._promotion_history),
                "scan_ms": round(time.time() * 1000 - t0, 1),
            },
            "phase_order": ["light", "rem", "deep"],
            "only_deep_writes_to_memory": True,
        }

    def generate_phase_signals_report(self) -> Dict[str, Any]:
        if not self._phase_signals:
            return {"status": "no_signals"}

        last_cycle = self._phase_signals[-3:]
        return {
            "last_cycle": {
                s.phase.value: {
                    "processed": s.candidates_processed,
                    "promoted": s.candidates_promoted,
                    "boost": round(s.signal_boost, 3),
                }
                for s in last_cycle
            },
            "total_signals": len(self._phase_signals),
            "current_phase": self._current_phase.value,
        }

    def get_long_term_memories(self, limit: int = 20) -> List[Dict]:
        return [
            m.to_dict() for m in sorted(
                self._long_term_memory.values(),
                key=lambda m: m.final_score, reverse=True,
            )[:limit]
        ]

    def get_candidates_by_score(self, min_score: float = 0.0) -> List[MemoryCandidate]:
        return sorted(
            [c for c in self._short_term_memory.values() if c.final_score >= min_score],
            key=lambda c: c.final_score, reverse=True,
        )

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "scan_count": self._scan_count,
            "short_term_count": len(self._short_term_memory),
            "long_term_count": len(self._long_term_memory),
            "total_promoted": len(self._promotion_history),
            "signal_weights": self.signal_weights,
            "thresholds": self.thresholds,
            "lookback_days": self.lookback_days,
            "current_phase": self._current_phase.value,
            "phase_signals_count": len(self._phase_signals),
        }


__all__ = [
    "DreamConsolidationPipeline",
    "DreamPhase",
    "MemoryCandidate",
    "PhaseSignal",
]
