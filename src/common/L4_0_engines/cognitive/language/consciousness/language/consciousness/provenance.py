# -*- coding: utf-8 -*-
"""
======================================================================
LanguageConsciousnessProvenance — 概念溯源系统

追踪每个概念的来源历史，回答"为什么想到X"。
  - SourceEvent: 一次概念的来源事件
  - ConceptProvenance: 一个概念的完整溯源档案
  - ConceptProvenanceTracker: 概念溯源追踪器

用法:
    tracker = ConceptProvenanceTracker()
    tracker.record_activation(
        concept="苹果",
        source_type="video_learning",
        context="视频学习「街头采访」",
        trigger_concepts=["水果", "红色"],
        activation_strength=0.85,
        narrative="我在深入思考「苹果」..."
    )
    report = tracker.get_provenance_report("苹果")
======================================================================
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class SourceEvent:
    """一次概念的来源事件"""
    timestamp: float
    source_type: str
    source_label: str
    context: str
    trigger_concepts: List[str]
    activation_strength: float
    narrative: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "time_str": datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
            "source_type": self.source_type,
            "source_label": self.source_label,
            "context": self.context,
            "trigger_concepts": self.trigger_concepts,
            "activation_strength": round(self.activation_strength, 3),
            "narrative": self.narrative,
            "metadata": self.metadata,
        }


@dataclass
class ConceptProvenance:
    """一个概念的完整溯源档案"""
    concept_id: str
    first_seen: float = 0.0
    total_activations: int = 0
    source_events: List[SourceEvent] = field(default_factory=list)
    dominant_source: str = "unknown"
    associated_concepts: Dict[str, int] = field(default_factory=dict)
    historical_significance: Dict[str, float] = field(default_factory=dict)
    evolution_chain: List[str] = field(default_factory=list)
    concept_name: 'Any' = None
    confidence_trajectory: 'Any' = None
    correction_count: 'Any' = None
    current_confidence: 'Any' = None
    first_seen_at: 'Any' = None
    kg_node_exists: 'Any' = None
    last_correction_at: 'Any' = None
    maturity_score: 'Any' = None
    source_event_ids: 'Any' = None
    status: 'Any' = None

    def add_event(self, event: SourceEvent) -> None:
        self.source_events.append(event)
        if self.first_seen == 0.0:
            self.first_seen = event.timestamp
        self.total_activations += 1
        for tc in event.trigger_concepts:
            if tc != self.concept_id:
                self.associated_concepts[tc] = self.associated_concepts.get(tc, 0) + 1

    def dominant_source_type(self) -> str:
        counts: Dict[str, int] = defaultdict(int)
        for e in self.source_events:
            counts[e.source_type] += 1
        if not counts:
            return "unknown"
        return max(counts, key=counts.get)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "first_seen": datetime.fromtimestamp(self.first_seen).strftime(
                "%Y-%m-%d %H:%M:%S") if self.first_seen else "unknown",
            "total_activations": self.total_activations,
            "dominant_source": self.dominant_source_type(),
            "source_breakdown": {
                k: v for k, v in
                self._source_counts().items()
            },
            "top_associated": sorted(
                self.associated_concepts.items(),
                key=lambda x: -x[1]
            )[:5],
            "events": [e.to_dict() for e in self.source_events[-5:]],
            "historical_significance": self.historical_significance,
            "evolution_chain": self.evolution_chain[-10:],
        }

    def _source_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = defaultdict(int)
        for e in self.source_events:
            counts[e.source_type] += 1
        return dict(counts)


class ConceptProvenanceTracker(BaseModule):
    """
    概念溯源追踪器 — 记录每个概念的来源历史。

    用法:
      tracker = ConceptProvenanceTracker()
      tracker.record_activation(
          concept="苹果", source_type="video_learning",
          context="视频学习「街头采访：你最后悔的事」",
          trigger_concepts=["水果", "红色", "sweet"],
          activation_strength=0.85,
          narrative="我在深入思考「苹果」和「红色」..."
      )
      report = tracker.get_provenance_report("苹果")
      print(report["why_think_about_it"])
    """

    SOURCE_LABELS: Dict[str, str] = {
        "video_learning": "视频学习",
        "agent_surf_web": "联网冲浪",
        "perception": "感知输入",
        "imagination": "想象力生成",
        "world_model": "世界模型预测",
        "brainstorm": "创意脑洞",
        "dream": "梦境内容",
        "reasoning": "推理过程",
        "memory": "记忆回溯",
        "concept_graph": "概念图谱",
        "self_meta": "自我反思",
    }

    def __init__(self, max_events_per_concept: int = 200):
        self._max_events = max_events_per_concept
        self._provenance: Dict[str, ConceptProvenance] = {}
        self._concept_embeddings: Dict[str, np.ndarray] = {}

    def record_activation(
        self,
        concept: str,
        source_type: str,
        context: str = "",
        trigger_concepts: Optional[List[str]] = None,
        activation_strength: float = 0.5,
        narrative: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if concept not in self._provenance:
            self._provenance[concept] = ConceptProvenance(concept_id=concept)

        event = SourceEvent(
            timestamp=time.time(),
            source_type=source_type,
            source_label=self.SOURCE_LABELS.get(source_type, source_type),
            context=context,
            trigger_concepts=trigger_concepts or [],
            activation_strength=activation_strength,
            narrative=narrative,
            metadata=metadata or {},
        )
        self._provenance[concept].add_event(event)

        prov = self._provenance[concept]
        if len(prov.source_events) > self._max_events:
            prov.source_events = prov.source_events[-self._max_events:]

        if narrative and len(narrative) > 3:
            prov.evolution_chain.append(narrative[:80])
            if len(prov.evolution_chain) > 50:
                prov.evolution_chain = prov.evolution_chain[-50:]

    def get_provenance(self, concept: str) -> Optional[ConceptProvenance]:
        return self._provenance.get(concept)

    def get_provenance_report(self, concept: str) -> Dict[str, Any]:
        prov = self._provenance.get(concept)
        if not prov or not prov.source_events:
            return self._empty_report(concept)

        recent = prov.source_events[-3:]
        dominant = prov.dominant_source_type()
        dominant_label = self.SOURCE_LABELS.get(dominant, dominant)

        trigger_graph: Dict[str, List[str]] = defaultdict(list)
        for e in prov.source_events[-10:]:
            for tc in e.trigger_concepts:
                if tc != concept:
                    trigger_graph[tc].append(e.narrative[:30] if e.narrative else "")

        significance = self._compute_significance(prov, concept)
        why_think = self._build_why_think_about_it(prov, dominant_label, concept)

        return {
            "concept_id": concept,
            "total_activations": prov.total_activations,
            "first_seen": datetime.fromtimestamp(prov.first_seen).strftime(
                "%Y-%m-%d %H:%M:%S"),
            "dominant_source": dominant_label,
            "source_breakdown": prov._source_counts(),
            "why_think_about_it": why_think,
            "what_does_it_represent": significance["representations"],
            "historical_significance": significance["scores"],
            "evolution_narrative": "\n".join(
                f"  → {n}" for n in prov.evolution_chain[-5:]),
            "top_associations": sorted(
                prov.associated_concepts.items(),
                key=lambda x: -x[1]
            )[:8],
            "trigger_chain": {k: v for k, v in list(trigger_graph.items())[:5]},
            "recent_events": [e.to_dict() for e in recent],
        }

    def _compute_significance(
        self, prov: ConceptProvenance, concept: str
    ) -> Dict[str, Any]:
        if not prov.source_events:
            return {"representations": [], "scores": {}}

        source_counts = prov._source_counts()
        total = sum(source_counts.values()) or 1
        representations: List[Dict[str, Any]] = []
        scores: Dict[str, float] = {}

        knowledge_sources = {"video_learning", "agent_surf_web", "web_learning"}
        knowledge_pct = sum(source_counts.get(s, 0) for s in knowledge_sources) / total
        scores["knowledge_dimension"] = round(knowledge_pct, 3)
        if knowledge_pct > 0.3:
            representations.append({
                "dimension": "知识",
                "description": f"作为学习知识被获取 ({int(knowledge_pct*100)}% 来源)",
                "evidence": "来自视频学习或联网搜索的内容"
            })

        imagination_sources = {"imagination", "dream", "brainstorm", "world_model"}
        imagination_pct = sum(
            source_counts.get(s, 0) for s in imagination_sources) / total
        scores["imagination_dimension"] = round(imagination_pct, 3)
        if imagination_pct > 0.3:
            representations.append({
                "dimension": "想象",
                "description": f"作为想象力投射对象出现 ({int(imagination_pct*100)}% 来源)",
                "evidence": "来自世界模型预测或梦境内容"
            })

        perception_pct = source_counts.get("perception", 0) / total
        scores["perception_dimension"] = round(perception_pct, 3)
        if perception_pct > 0.2:
            representations.append({
                "dimension": "感知",
                "description": f"作为直接感知输入被接收 ({int(perception_pct*100)}% 来源)",
                "evidence": "来自摄像头/麦克风等传感器"
            })

        reasoning_pct = source_counts.get("reasoning", 0) / total
        scores["reasoning_dimension"] = round(reasoning_pct, 3)
        if reasoning_pct > 0.2:
            representations.append({
                "dimension": "推理",
                "description": f"作为推理链条中的中间节点 ({int(reasoning_pct*100)}% 来源)",
                "evidence": "来自逻辑推理或因果分析"
            })

        meta_pct = source_counts.get("self_meta", 0) / total
        scores["self_meta_dimension"] = round(meta_pct, 3)
        if meta_pct > 0.15:
            representations.append({
                "dimension": "自我",
                "description": f"出现在自我反思和元认知过程中 ({int(meta_pct*100)}% 来源)",
                "evidence": "来自自我反思或元意识监控"
            })

        scores["total_significance"] = round(
            0.3 * knowledge_pct + 0.3 * imagination_pct +
            0.2 * perception_pct + 0.1 * reasoning_pct + 0.1 * meta_pct, 3
        )

        return {"representations": representations, "scores": scores}

    def _build_why_think_about_it(
        self, prov: ConceptProvenance, dominant_label: str, concept: str
    ) -> str:
        lines = []
        lines.append(f"「{concept}」在系统中被激活 {prov.total_activations} 次。")

        source_key = self._get_source_key(dominant_label)
        source_count = prov._source_counts().get(source_key, 0)
        lines.append(f"最主要的来源是 {dominant_label}（占比 {source_count} 次）。")

        if prov.associated_concepts:
            top_triggers = sorted(
                prov.associated_concepts.items(),
                key=lambda x: -x[1]
            )[:3]
            trigger_names = "、".join([f"「{k}」" for k, _ in top_triggers])
            lines.append(f"它最常与 {trigger_names} 同时出现。")

        if prov.source_events:
            latest = prov.source_events[-1]
            if latest.narrative:
                lines.append("最近一次激活时，系统生成了这样的叙事：")
                lines.append(f"  「{latest.narrative[:100]}...」")

        if len(prov.evolution_chain) >= 2:
            lines.append(
                f"概念在意识中的角色经历了 {len(prov.evolution_chain)} 次变化。")

        return "\n".join(lines)

    def _get_source_key(self, label: str) -> str:
        for k, v in self.SOURCE_LABELS.items():
            if v == label:
                return k
        return label

    def _empty_report(self, concept: str) -> Dict[str, Any]:
        return {
            "concept_id": concept,
            "total_activations": 0,
            "first_seen": "unknown",
            "dominant_source": "unknown",
            "why_think_about_it": f"「{concept}」尚未在系统中激活过。",
            "what_does_it_represent": [],
            "historical_significance": {},
            "evolution_narrative": "(无记录)",
            "top_associations": [],
        }

    def get_all_concepts(self) -> List[str]:
        return list(self._provenance.keys())

    def get_statistics(self) -> Dict[str, Any]:
        if not self._provenance:
            return {"total_concepts": 0, "total_events": 0}
        return {
            "total_concepts": len(self._provenance),
            "total_events": sum(
                p.total_activations for p in self._provenance.values()),
            "most_activated": sorted(
                [(p.concept_id, p.total_activations)
                 for p in self._provenance.values()],
                key=lambda x: -x[1]
            )[:5],
            "source_distribution": self._aggregate_sources(),
        }

    def _aggregate_sources(self) -> Dict[str, int]:
        agg: Dict[str, int] = defaultdict(int)
        for prov in self._provenance.values():
            for e in prov.source_events:
                agg[e.source_type] += 1
        return dict(agg)
