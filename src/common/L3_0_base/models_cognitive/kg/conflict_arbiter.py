# -*- coding: utf-8 -*-
import time
from typing import Dict, Tuple, Optional, Any, List, Set
from dataclasses import dataclass, field
from enum import Enum
import logging

from .source_layer import (
    KGSourceLayerRegistry, FactRecord,
)
from .slice_manager import KGSliceManager
from common.L3_0_base import BaseModule


class ArbitrationStrategy(Enum):
    HIGHEST_PRIORITY = "highest_priority"
    NEWEST = "newest"
    MOST_CONSENSUS = "most_consensus"
    ASK_USER = "ask_user"
    MERGE_ALL = "merge_all"


class ConflictStatus(Enum):
    NO_CONFLICT = "no_conflict"
    RESOLVED_AUTO = "resolved_auto"
    RESOLVED_BY_USER = "resolved_by_user"
    UNRESOLVED = "unresolved"
    RETRACTED = "retracted"


@dataclass
class ArbitrationResult:
    subject: str
    predicate: str
    status: ConflictStatus = ConflictStatus.NO_CONFLICT
    chosen_object: str = ""
    chosen_source: str = ""
    chosen_confidence: float = 0.0
    strategy_used: ArbitrationStrategy = ArbitrationStrategy.HIGHEST_PRIORITY
    all_candidates: List[Dict[str, Any]] = field(default_factory=list)
    conflict_reason: str = ""
    user_decision: Optional[Dict[str, Any]] = None
    resolved_at: float = 0.0
    message: str = ""

    def __post_init__(self):
        if self.resolved_at == 0.0:
            self.resolved_at = time.time()

    def is_single_source(self) -> bool:
        return len(set(c["source_name"] for c in self.all_candidates)) <= 1


class KGConflictArbiter(BaseModule):
    """
    知识图谱多源冲突仲裁器

    核心场景：
    1. 书籍A（1990年印刷）记载冥卫一绕行周期6.387天
    2. 论文B（2020年发表）修正为6.38723天
    3. 论坛帖子C声称冥卫一已消失（谣言）

    仲裁流程：
    ┌──────────────────────────────────────────────────┐
    │  query_all_layers(subject, predicate)             │
    │         ↓                                        │
    │  检测冲突：多个来源对同一事实给出不同值            │
    │         ↓                                        │
    │  ┌─ highest_priority → 选优先级最高的来源层       │
    │  ├─ newest          → 选发布时间最新的            │
    │  ├─ most_consensus  → 选最多来源支持的值          │
    │  ├─ ask_user        → 返回所有候选，等用户裁决    │
    │  └─ merge_all       → 返回所有版本，不裁决        │
    │         ↓                                        │
    │  返回 ArbitrationResult（含裁决结果和所有候选）    │
    └──────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        source_registry: KGSourceLayerRegistry,
        slice_mgr: Optional[KGSliceManager] = None,
        default_strategy: ArbitrationStrategy = ArbitrationStrategy.HIGHEST_PRIORITY,
    ):
        super().__init__(name='KGConflictArbiter')
        self.registry = source_registry
        self.slice_mgr = slice_mgr
        self.default_strategy = default_strategy

        self._arbitration_history: List[ArbitrationResult] = []
        self._user_decisions: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def query(
        self,
        subject: str,
        predicate: str,
        strategy: Optional[ArbitrationStrategy] = None,
        preferred_source: Optional[str] = None,
        require_user_arbitration: bool = False,
        min_confidence: float = 0.0,
    ) -> ArbitrationResult:
        if strategy is None:
            strategy = self.default_strategy

        raw = self.registry.query_all_layers(subject, predicate)
        if not raw:
            return ArbitrationResult(
                subject=subject,
                predicate=predicate,
                status=ConflictStatus.NO_CONFLICT,
                message=f"所有来源中均未找到关于 ({subject}, {predicate}) 的知识",
            )

        candidates = self._collect_candidates(raw, min_confidence)

        if len(candidates) == 0:
            return ArbitrationResult(
                subject=subject, predicate=predicate,
                status=ConflictStatus.NO_CONFLICT,
                message=f"({subject}, {predicate}) 存在但无满足置信度阈值的记录",
            )

        uniques = set(c["object"] for c in candidates)
        if len(uniques) == 1:
            c = candidates[0]
            return ArbitrationResult(
                subject=subject, predicate=predicate,
                status=ConflictStatus.NO_CONFLICT,
                chosen_object=c["object"],
                chosen_source=c["source_name"],
                chosen_confidence=c["best_confidence"],
                all_candidates=candidates,
                message=f"所有来源一致: {c['object']} (来自 {c['source_name']})",
            )

        if preferred_source:
            return self._arbitrate_by_source(
                subject, predicate, preferred_source, candidates, strategy
            )

        if require_user_arbitration:
            return self._ask_user(subject, predicate, candidates)

        result = self._execute_strategy(subject, predicate, candidates, strategy)
        self._arbitration_history.append(result)
        if len(self._arbitration_history) > 200:
            self._arbitration_history.pop(0)

        return result

    def query_with_time(
        self,
        subject: str,
        predicate: str,
        user_query_time: Optional[float] = None,
        strategy: Optional[ArbitrationStrategy] = None,
    ) -> ArbitrationResult:
        if user_query_time is None:
            return self.query(subject, predicate, strategy)

        if self.slice_mgr is None:
            return self.query(subject, predicate, strategy)

        slice_id = self.slice_mgr.get_slice_at_time(user_query_time)
        if slice_id is None:
            return self.query(subject, predicate, strategy)

        nodes, edges = self.slice_mgr.load_nodes_edges(slice_id)

        candidates = []
        for s, t, r, a in edges:
            if s == subject and r == predicate:
                conf = a.get("confidence", 0.5) if a else 0.5
                candidates.append({
                    "object": t,
                    "source_name": f"KG快照@{user_query_time:.0f}",
                    "trust": "verified",
                    "priority": 10,
                    "best_confidence": conf,
                    "source_count": 1,
                    "conflict": False,
                    "sources": [],
                })

        if not candidates:
            return ArbitrationResult(
                subject=subject, predicate=predicate,
                status=ConflictStatus.NO_CONFLICT,
                message=f"在 {user_query_time:.0f} 时间的 KG 快照中未找到 ({subject}, {predicate})",
            )

        return ArbitrationResult(
            subject=subject, predicate=predicate,
            status=ConflictStatus.NO_CONFLICT,
            chosen_object=candidates[0]["object"],
            chosen_source=candidates[0]["source_name"],
            chosen_confidence=candidates[0]["best_confidence"],
            all_candidates=candidates,
            message=f"根据 {user_query_time:.0f} 时间的快照: {candidates[0]['object']}",
        )

    def resolve_by_user(
        self,
        subject: str,
        predicate: str,
        chosen_object: str,
        reason: str = "",
    ) -> ArbitrationResult:
        key = (subject, predicate)
        self._user_decisions[key] = {
            "chosen_object": chosen_object,
            "reason": reason,
            "decided_at": time.time(),
        }

        return ArbitrationResult(
            subject=subject, predicate=predicate,
            status=ConflictStatus.RESOLVED_BY_USER,
            chosen_object=chosen_object,
            chosen_source="user_decision",
            chosen_confidence=1.0,
            strategy_used=ArbitrationStrategy.ASK_USER,
            user_decision={"chosen": chosen_object, "reason": reason},
            message=f"用户裁决: {predicate} = {chosen_object}" + (f"（原因: {reason}）" if reason else ""),
        )

    def get_conflicting_pairs(self) -> List[Dict[str, Any]]:
        all_keys: Set[Tuple[str, str]] = set()
        for lid in self.registry._layer_facts:
            for key in self.registry._layer_facts[lid]:
                all_keys.add(key)

        conflicts = []
        for subj, pred in all_keys:
            raw = self.registry.query_all_layers(subj, pred)
            if len(raw) <= 1:
                continue
            objects = set()
            for records in raw.values():
                for rec in records:
                    if not rec.is_retracted:
                        objects.add(rec.object)
            if len(objects) > 1:
                sources = []
                for lid, records in raw.items():
                    layer = self.registry.get_layer(lid)
                    sources.append({
                        "layer_id": lid,
                        "source_name": layer.name if layer else lid,
                        "values": list(set(r.object for r in records if not r.is_retracted)),
                    })
                conflicts.append({
                    "subject": subj,
                    "predicate": pred,
                    "conflicting_values": list(objects),
                    "source_count": len(sources),
                    "sources": sources,
                })

        return sorted(conflicts, key=lambda c: len(c["conflicting_values"]), reverse=True)

    def execute_full_audit(self) -> Dict[str, Any]:
        conflicts = self.get_conflicting_pairs()
        resolved = 0
        unresolved = 0

        for c in conflicts:
            key = (c["subject"], c["predicate"])
            if key in self._user_decisions:
                resolved += 1
            else:
                # try auto-resolve
                result = self.query(c["subject"], c["predicate"])
                if result.status in (ConflictStatus.NO_CONFLICT, ConflictStatus.RESOLVED_AUTO):
                    resolved += 1
                else:
                    unresolved += 1

        return {
            "total_conflicts": len(conflicts),
            "resolved": resolved,
            "unresolved": unresolved,
            "conflicts": [
                {
                    "subject": c["subject"],
                    "predicate": c["predicate"],
                    "values": c["conflicting_values"],
                    "source_count": c["source_count"],
                }
                for c in conflicts[:20]
            ],
        }

    def _collect_candidates(
        self, raw: Dict[str, List[FactRecord]], min_confidence: float
    ) -> List[Dict[str, Any]]:
        self.registry.query_merged(
            list(raw.keys())[0] if len(raw) == 1 else "",
            "placeholder",
        )

        candidates = []
        for lid, records in raw.items():
            layer = self.registry.get_layer(lid)
            source_name = layer.name if layer else lid
            trust = layer.trust.value if layer else "standard"
            priority = layer.priority if layer else 5

            for rec in records:
                if rec.is_retracted:
                    continue
                if rec.confidence < min_confidence:
                    continue
                candidates.append({
                    "object": rec.object,
                    "source_name": source_name,
                    "source_layer_id": lid,
                    "trust": trust,
                    "priority": priority,
                    "best_confidence": rec.confidence,
                    "evidence": rec.evidence[:200],
                    "pub_time": rec.pub_time,
                    "know_time": rec.know_time,
                    "record_id": rec.record_id,
                    "source_count": 1,
                    "conflict": False,
                    "sources": [],
                })

        return sorted(
            candidates,
            key=lambda c: (c["priority"], c["best_confidence"]),
            reverse=True,
        )

    def _execute_strategy(
        self,
        subject: str,
        predicate: str,
        candidates: List[Dict[str, Any]],
        strategy: ArbitrationStrategy,
    ) -> ArbitrationResult:
        if strategy == ArbitrationStrategy.HIGHEST_PRIORITY:
            return self._arbitrate_highest_priority(subject, predicate, candidates)

        elif strategy == ArbitrationStrategy.NEWEST:
            return self._arbitrate_newest(subject, predicate, candidates)

        elif strategy == ArbitrationStrategy.MOST_CONSENSUS:
            return self._arbitrate_consensus(subject, predicate, candidates)

        elif strategy == ArbitrationStrategy.MERGE_ALL:
            return self._arbitrate_merge_all(subject, predicate, candidates)

        elif strategy == ArbitrationStrategy.ASK_USER:
            return self._ask_user(subject, predicate, candidates)

        return self._ask_user(subject, predicate, candidates)

    def _arbitrate_highest_priority(
        self, subject: str, predicate: str, candidates: List[Dict[str, Any]]
    ) -> ArbitrationResult:
        best = max(candidates, key=lambda c: (c["priority"], c["best_confidence"]))
        return ArbitrationResult(
            subject=subject, predicate=predicate,
            status=ConflictStatus.RESOLVED_AUTO,
            chosen_object=best["object"],
            chosen_source=best["source_name"],
            chosen_confidence=best["best_confidence"],
            strategy_used=ArbitrationStrategy.HIGHEST_PRIORITY,
            all_candidates=candidates,
            conflict_reason=f"存在 {len(candidates)} 个不同版本，依最高优先级来源选定",
            message=f"依最高优先级来源（{best['source_name']}，优先级={best['priority']}）: {best['object']}",
        )

    def _arbitrate_newest(
        self, subject: str, predicate: str, candidates: List[Dict[str, Any]]
    ) -> ArbitrationResult:
        best = max(candidates, key=lambda c: c.get("pub_time", c.get("know_time", 0)))
        return ArbitrationResult(
            subject=subject, predicate=predicate,
            status=ConflictStatus.RESOLVED_AUTO,
            chosen_object=best["object"],
            chosen_source=best["source_name"],
            chosen_confidence=best["best_confidence"],
            strategy_used=ArbitrationStrategy.NEWEST,
            all_candidates=candidates,
            conflict_reason=f"存在 {len(candidates)} 个不同版本，依最新发布时间选定",
            message=f"依最新发布时间（{best['source_name']}）: {best['object']}",
        )

    def _arbitrate_consensus(
        self, subject: str, predicate: str, candidates: List[Dict[str, Any]]
    ) -> ArbitrationResult:
        from collections import Counter
        obj_counts = Counter(c["object"] for c in candidates)
        most_common_obj, count = obj_counts.most_common(1)[0]

        consensus_candidates = [c for c in candidates if c["object"] == most_common_obj]
        best = max(consensus_candidates, key=lambda c: c["best_confidence"])

        return ArbitrationResult(
            subject=subject, predicate=predicate,
            status=ConflictStatus.RESOLVED_AUTO,
            chosen_object=most_common_obj,
            chosen_source=best["source_name"],
            chosen_confidence=best["best_confidence"],
            strategy_used=ArbitrationStrategy.MOST_CONSENSUS,
            all_candidates=candidates,
            conflict_reason=f"存在 {len(candidates)} 个不同版本，{count}/{len(candidates)} 个来源支持 {most_common_obj}",
            message=f"来源共识（{count}/{len(candidates)}）: {most_common_obj}",
        )

    def _arbitrate_merge_all(
        self, subject: str, predicate: str, candidates: List[Dict[str, Any]]
    ) -> ArbitrationResult:
        versions = "\n".join(
            f"  - {c['source_name']}（置信度 {c['best_confidence']:.2f}）: {c['object']}"
            for c in candidates[:5]
        )
        return ArbitrationResult(
            subject=subject, predicate=predicate,
            status=ConflictStatus.UNRESOLVED,
            chosen_object="",
            chosen_source="",
            strategy_used=ArbitrationStrategy.MERGE_ALL,
            all_candidates=candidates,
            conflict_reason=f"存在 {len(candidates)} 个不同版本",
            message=f"关于 {subject} 的 {predicate}，存在多个版本：\n{versions}\n请核实。",
        )

    def _ask_user(
        self, subject: str, predicate: str, candidates: List[Dict[str, Any]]
    ) -> ArbitrationResult:
        return ArbitrationResult(
            subject=subject, predicate=predicate,
            status=ConflictStatus.UNRESOLVED,
            chosen_object="",
            chosen_source="",
            strategy_used=ArbitrationStrategy.ASK_USER,
            all_candidates=candidates,
            conflict_reason=f"存在 {len(candidates)} 个冲突版本，需要用户裁决",
            message=f"关于 {subject} 的 {predicate}，以下来源给出了不同答案，请选择可信版本",
        )

    def _arbitrate_by_source(
        self,
        subject: str,
        predicate: str,
        preferred_source: str,
        candidates: List[Dict[str, Any]],
        fallback: ArbitrationStrategy,
    ) -> ArbitrationResult:
        matching = [
            c for c in candidates if c["source_name"] == preferred_source
        ]
        if matching:
            best = matching[0]
            return ArbitrationResult(
                subject=subject, predicate=predicate,
                status=ConflictStatus.RESOLVED_AUTO,
                chosen_object=best["object"],
                chosen_source=best["source_name"],
                chosen_confidence=best["best_confidence"],
                strategy_used=ArbitrationStrategy.HIGHEST_PRIORITY,
                all_candidates=candidates,
                message=f"根据指定来源 {preferred_source}: {best['object']}",
            )
        return self._execute_strategy(subject, predicate, candidates, fallback)

    def get_statistics(self) -> Dict[str, Any]:
        conflicts = self.get_conflicting_pairs()
        return {
            "total_arbitrations": len(self._arbitration_history),
            "pending_conflicts": len(conflicts),
            "user_decisions": len(self._user_decisions),
            "registry_stats": self.registry.get_statistics(),
        }


__all__ = [
    "ArbitrationStrategy",
    "ConflictStatus",
    "ArbitrationResult",
    "KGConflictArbiter",
]
