
from __future__ import annotations

from common.L3_0_base import BaseModule

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RealityAnchor:
    anchor_id: str = ""
    dream_narrative: str = ""
    real_activity_source: str = ""
    real_events: List[Dict[str, Any]] = field(default_factory=list)
    grounding_confidence: float = 0.0
    is_nightmare: bool = False
    tagged_domains: List[str] = field(default_factory=list)
    novelty_score: float = 0.0
    timestamp: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "id": self.anchor_id[:12],
            "narrative": self.dream_narrative[:200],
            "source": self.real_activity_source[:60],
            "confidence": round(self.grounding_confidence, 3),
            "nightmare": self.is_nightmare,
            "domains": self.tagged_domains[:5],
            "novelty": round(self.novelty_score, 3),
        }


@dataclass
class ExploredTerritory:
    domain: str = ""
    visit_count: int = 0
    total_novelty: float = 0.0
    avg_confidence: float = 0.0
    last_explored: float = 0.0
    saturation_score: float = 0.0
    child_domains: List[str] = field(default_factory=list)

    def is_saturated(self, threshold: float = 0.85,
                       min_visits: int = 5) -> bool:
        return self.visit_count >= min_visits and self.saturation_score >= threshold

    def to_dict(self) -> Dict:
        return {
            "domain": self.domain,
            "visits": self.visit_count,
            "novelty": round(self.total_novelty, 3),
            "saturation": round(self.saturation_score, 3),
            "children": self.child_domains[:5],
        }


_DOMAIN_NEIGHBOR_MAP: Dict[str, List[str]] = {
    "memory": ["consciousness", "learning", "recall"],
    "consciousness": ["memory", "self-awareness", "continuity"],
    "security": ["isolation", "verification", "chamber"],
    "isolation": ["security", "sandbox", "chamber"],
    "spatial": ["vision", "geometry", "inference"],
    "vision": ["spatial", "multi-modal", "rendering"],
    "genetic": ["evolution", "optimization", "mutation"],
    "evolution": ["genetic", "learning", "adaptation"],
    "knowledge": ["graph", "reasoning", "semantics"],
    "reasoning": ["knowledge", "logic", "inference"],
    "emotion": ["consciousness", "mood", "expression"],
    "creativity": ["imagination", "dream", "innovation"],
}


class DreamRealityAnchoringSystem(BaseModule):

    def __init__(self, consolidation_pipeline: Any = None,
                   max_anchors: int = 1000,
                   saturation_threshold: float = 0.85,
                   min_visits_for_saturation: int = 5,
                   creativity_boost_weight: float = 0.3):
        self._pipeline = consolidation_pipeline
        self.max_anchors = max_anchors
        self.saturation_threshold = saturation_threshold
        self.min_visits_for_saturation = min_visits_for_saturation
        self.creativity_boost_weight = creativity_boost_weight

        self._anchors: Dict[str, RealityAnchor] = {}
        self._territories: Dict[str, ExploredTerritory] = {}
        self._anchor_count = 0
        self._saturated_domains: Set[str] = set()

    def ground_dream(self, dream_narrative: str,
                       real_events: List[Dict[str, Any]] = None,
                       dream_tags: List[str] = None,
                       is_nightmare: bool = False) -> RealityAnchor:
        self._anchor_count += 1
        aid = hashlib.md5(
            f"{dream_narrative[:200]}_{time.time_ns()}".encode(),
        ).hexdigest()[:16]

        real_events = real_events or []
        dream_tags = dream_tags or self._extract_tags(dream_narrative)

        grounding_confidence = self._compute_grounding(
            dream_narrative, real_events, dream_tags,
        )

        source = self._infer_source(real_events)

        novel_tags = self._find_novel_domains(dream_tags)
        novelty_score = len(novel_tags) / max(len(dream_tags), 1)

        anchor = RealityAnchor(
            anchor_id=aid,
            dream_narrative=dream_narrative,
            real_activity_source=source,
            real_events=real_events,
            grounding_confidence=grounding_confidence,
            is_nightmare=is_nightmare,
            tagged_domains=dream_tags,
            novelty_score=novelty_score,
            timestamp=time.time(),
        )

        self._anchors[aid] = anchor

        for domain in dream_tags:
            self._update_territory(domain, anchor)

        if len(self._anchors) > self.max_anchors:
            oldest = sorted(self._anchors.keys(),
                              key=lambda k: self._anchors[k].timestamp)[:100]
            for k in oldest:
                del self._anchors[k]

        return anchor

    def _extract_tags(self, narrative: str) -> List[str]:
        narrative_lower = narrative.lower()
        tags = []
        for domain, neighbors in _DOMAIN_NEIGHBOR_MAP.items():
            if domain in narrative_lower:
                tags.append(domain)
            for neighbor in neighbors:
                if neighbor in narrative_lower and neighbor not in tags:
                    tags.append(neighbor)
        if not tags:
            keywords = ["memory", "learning", "pattern", "weight",
                          "knowledge", "recall"]
            tags.extend([kw for kw in keywords if kw in narrative_lower])
        if not tags:
            tags = ["general"]
        return tags

    def _compute_grounding(self, narrative: str,
                             real_events: List[Dict[str, Any]],
                             tags: List[str]) -> float:
        if not real_events:
            return 0.3
        tag_set = set(tags)
        event_hits = 0
        for event in real_events:
            event_text = str(event.get("content", event.get("text", ""))).lower()
            event_tags = set(event.get("tags", []))
            if tag_set & event_tags:
                event_hits += 1
            elif any(tag in event_text for tag in tag_set):
                event_hits += 0.5
        return min(1.0, 0.3 + event_hits / max(len(real_events), 1) * 0.7)

    def _infer_source(self, real_events: List[Dict[str, Any]]) -> str:
        sources: Dict[str, int] = {}
        for event in real_events:
            src = str(event.get("source", "unknown"))
            sources[src] = sources.get(src, 0) + 1
        return max(sources, key=sources.get) if sources else "memory_core"

    def _find_novel_domains(self, tags: List[str]) -> List[str]:
        novel = []
        for tag in tags:
            if tag not in self._territories:
                novel.append(tag)
            elif self._territories[tag].visit_count < self.min_visits_for_saturation:
                novel.append(tag)
        return novel

    def _update_territory(self, domain: str, anchor: RealityAnchor):
        if domain not in self._territories:
            self._territories[domain] = ExploredTerritory(
                domain=domain, last_explored=time.time(),
            )

        territory = self._territories[domain]
        territory.visit_count += 1
        territory.total_novelty += anchor.novelty_score
        territory.avg_confidence = (
            (territory.avg_confidence * (territory.visit_count - 1)
             + anchor.grounding_confidence) / territory.visit_count
        )
        territory.last_explored = time.time()
        territory.saturation_score = self._compute_saturation(territory)

        for dep_domain in set(anchor.tagged_domains) - {domain}:
            if dep_domain not in territory.child_domains:
                territory.child_domains.append(dep_domain)
                territory.child_domains = territory.child_domains[:10]

        if territory.is_saturated(self.saturation_threshold,
                                    self.min_visits_for_saturation):
            self._saturated_domains.add(domain)

    def _compute_saturation(self, territory: ExploredTerritory) -> float:
        repeat_penalty = 1.0 - 0.05 * territory.visit_count
        novelty_factor = max(0.1, 1.0 - territory.total_novelty)
        confidence_bonus = 0.1 * territory.avg_confidence
        return min(1.0, repeat_penalty * novelty_factor + confidence_bonus)

    def get_explored_territories(self) -> List[Dict]:
        return [t.to_dict() for t in sorted(
            self._territories.values(),
            key=lambda t: t.visit_count, reverse=True,
        )]

    def get_saturated_domains(self) -> Set[str]:
        return set(self._saturated_domains)

    def get_unexplored_neighbors(self, explored_tags: List[str],
                                    max_suggest: int = 5) -> List[str]:
        all_neighbors: Set[str] = set()
        for tag in explored_tags:
            neighbors = _DOMAIN_NEIGHBOR_MAP.get(tag, [])
            for n in neighbors:
                if n not in self._saturated_domains and n not in explored_tags:
                    all_neighbors.add(n)

        scored: List[Tuple[str, float]] = []
        for domain in all_neighbors:
            territory = self._territories.get(domain)
            if territory is None:
                score = 1.0
            else:
                score = max(0.0, 1.0 - territory.saturation_score)
            scored.append((domain, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [d for d, _ in scored[:max_suggest]]

    def get_cognitive_loop_risk(self) -> float:
        if not self._anchors:
            return 0.0
        recent_anchors = sorted(
            self._anchors.values(),
            key=lambda a: a.timestamp, reverse=True,
        )[:20]
        if len(recent_anchors) < 5:
            return 0.0
        tag_patterns: Dict[str, int] = {}
        for anchor in recent_anchors:
            for tag in anchor.tagged_domains:
                tag_patterns[tag] = tag_patterns.get(tag, 0) + 1
        max_repeats = max(tag_patterns.values()) if tag_patterns else 0
        return min(1.0, max_repeats / len(recent_anchors))

    def get_novelty_guidance(self, current_tags: List[str],
                                n_suggest: int = 3) -> Dict[str, Any]:
        saturated = self.get_saturated_domains()
        unexplored = self.get_unexplored_neighbors(
            list(set(current_tags) | saturated), max_suggest=n_suggest,
        )

        loop_risk = self.get_cognitive_loop_risk()

        guidance_weight = 1.0
        if loop_risk >= 0.7:
            guidance_weight = 2.0
        elif loop_risk >= 0.4:
            guidance_weight = 1.5

        return {
            "saturated_domains": list(saturated),
            "unexplored_neighbors": unexplored,
            "loop_risk": round(loop_risk, 3),
            "guidance_weight": guidance_weight,
            "recommendation": (
                "CRITICAL: 认知循环风险={:.1%}. 强制探索: {}"
                .format(loop_risk, unexplored[:3])
                if loop_risk >= 0.7 else
                "探索未饱和领域: {}".format(unexplored[:3])
                if unexplored else
                "当前探索覆盖充分"
            ),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_anchors": self._anchor_count,
            "active_anchors": len(self._anchors),
            "explored_territories": len(self._territories),
            "saturated_domains": len(self._saturated_domains),
            "domains": {d: t.to_dict() for d, t in
                          sorted(self._territories.items(),
                                 key=lambda x: x[1].visit_count,
                                 reverse=True)[:10]},
            "loop_risk": round(self.get_cognitive_loop_risk(), 3),
        }


__all__ = [
    "DreamRealityAnchoringSystem",
    "RealityAnchor",
    "ExploredTerritory",
]
