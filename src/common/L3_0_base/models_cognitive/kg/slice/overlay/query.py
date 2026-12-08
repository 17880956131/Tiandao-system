# -*- coding: utf-8 -*-
import math
import time
from typing import Dict, Tuple, Optional, Any, List
from dataclasses import dataclass, field
import logging

from common.L3_0_base import BaseModule
from common.L3_0_base.models_cognitive.kg.slice_manager import KGSliceManager, QueryMode


@dataclass
class OverlayResult:
    subject: str = ""
    predicate: str = ""
    object: str = ""
    confidence: float = 0.0
    source_slice_id: str = ""
    aggregation_mode: str = "current"
    decay_weight: float = 1.0
    total_slices_queried: int = 0
    slices_with_match: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class KGSliceOverlayQuery(BaseModule):
    """
    知识图谱切片叠加查询引擎

    四种查询模式：
    1. CURRENT    — 仅查询最新切片（默认）
    2. TIME_POINT — 查询指定时间点的切片
    3. DECAY_AVG  — 叠加最近N个切片，按时间指数衰减加权
    4. DIFF       — 比较两个切片，返回差异

    时间衰减加权公式：
        C_agg = Σ(c_i * e^{-λ*(t_now - t_i)}) / Σ(e^{-λ*(t_now - t_i)})
    """

    def __init__(
        self,
        slice_mgr: KGSliceManager,
        decay_lambda: float = 0.01,
        default_num_slices: int = 10,
    ):
        super().__init__(name='KGSliceOverlayQuery')
        self.slice_mgr = slice_mgr
        self.decay_lambda = decay_lambda
        self.default_num_slices = default_num_slices

    def query(
        self,
        subject: str,
        predicate: str,
        mode: QueryMode = QueryMode.CURRENT,
        time_point: Optional[float] = None,
        num_slices: Optional[int] = None,
        min_confidence: float = 0.0,
    ) -> Optional[OverlayResult]:
        if mode == QueryMode.CURRENT:
            return self._query_current(subject, predicate, min_confidence)

        elif mode == QueryMode.TIME_POINT:
            return self._query_time_point(subject, predicate, time_point, min_confidence)

        elif mode == QueryMode.DECAY_AVG:
            return self._query_decay_avg(
                subject, predicate, num_slices or self.default_num_slices, min_confidence
            )

        elif mode == QueryMode.DIFF:
            return self._query_current(subject, predicate, min_confidence)

        return None

    def query_edges(
        self,
        node_id: str,
        mode: QueryMode = QueryMode.CURRENT,
        time_point: Optional[float] = None,
        num_slices: Optional[int] = None,
    ) -> List[Tuple[str, str, str, Dict]]:
        if mode == QueryMode.CURRENT:
            sid = self.slice_mgr.get_recent_slices(1)
            if sid:
                _, edges = self.slice_mgr.load_nodes_edges(sid[0])
                return [(s, t, r, a) for s, t, r, a in edges if s == node_id or t == node_id]
            return []

        elif mode == QueryMode.TIME_POINT and time_point is not None:
            sid = self.slice_mgr.get_slice_at_time(time_point)
            if sid:
                _, edges = self.slice_mgr.load_nodes_edges(sid)
                return [(s, t, r, a) for s, t, r, a in edges if s == node_id or t == node_id]
            return []

        elif mode == QueryMode.DECAY_AVG:
            n = num_slices or self.default_num_slices
            slice_ids = self.slice_mgr.get_recent_slices(n)
            all_edges: Dict[Tuple, List[float]] = {}
            now = time.time()

            for sid in slice_ids:
                slc_meta = self._load_slice_meta(sid)
                age = now - (slc_meta.get("end_time", now)) if slc_meta else 1
                weight = math.exp(-self.decay_lambda * age)

                _, edges = self.slice_mgr.load_nodes_edges(sid)
                for s, t, r, a in edges:
                    if s == node_id or t == node_id:
                        key = (s, t, r)
                        if key not in all_edges:
                            all_edges[key] = []
                        all_edges[key].append(weight)

            results = []
            threshold = 0.3 * max(1, len(slice_ids))
            for (s, t, r), weights in all_edges.items():
                if sum(weights) >= threshold:
                    results.append((s, t, r, {"decay_score": sum(weights) / len(slice_ids)}))

            return results

        return []

    def _query_current(
        self, subject: str, predicate: str, min_confidence: float
    ) -> Optional[OverlayResult]:
        sid = self.slice_mgr.get_recent_slices(1)
        if not sid:
            return None

        nodes, edges = self.slice_mgr.load_nodes_edges(sid[0])
        for s, t, r, a in edges:
            if s == subject and r == predicate:
                conf = a.get("confidence", 0.5) if a else 0.5
                if conf >= min_confidence:
                    return OverlayResult(
                        subject=subject, predicate=predicate, object=t,
                        confidence=conf, source_slice_id=sid[0],
                        aggregation_mode="current",
                    )

        if subject in nodes:
            node_attrs = nodes[subject]
            if predicate in node_attrs:
                return OverlayResult(
                    subject=subject, predicate=predicate,
                    object=str(node_attrs[predicate]),
                    confidence=node_attrs.get("confidence", 0.5),
                    source_slice_id=sid[0],
                    aggregation_mode="current",
                )

        return None

    def _query_time_point(
        self, subject: str, predicate: str,
        time_point: Optional[float], min_confidence: float,
    ) -> Optional[OverlayResult]:
        if time_point is None:
            return self._query_current(subject, predicate, min_confidence)

        sid = self.slice_mgr.get_slice_at_time(time_point)
        if not sid:
            return None

        nodes, edges = self.slice_mgr.load_nodes_edges(sid)
        for s, t, r, a in edges:
            if s == subject and r == predicate:
                conf = a.get("confidence", 0.5) if a else 0.5
                if conf >= min_confidence:
                    return OverlayResult(
                        subject=subject, predicate=predicate, object=t,
                        confidence=conf, source_slice_id=sid,
                        aggregation_mode="time_point",
                    )

        return None

    def _query_decay_avg(
        self, subject: str, predicate: str,
        num_slices: int, min_confidence: float,
    ) -> Optional[OverlayResult]:
        slice_ids = self.slice_mgr.get_recent_slices(num_slices)
        if not slice_ids:
            return None

        now = time.time()
        weighted_values: Dict[str, float] = {}
        total_weight = 0.0
        total_slices = len(slice_ids)
        slices_matched = 0

        for sid in slice_ids:
            slc_meta = self._load_slice_meta(sid)
            age = now - (slc_meta.get("end_time", now)) if slc_meta else 1
            weight = math.exp(-self.decay_lambda * age)

            nodes, edges = self.slice_mgr.load_nodes_edges(sid)
            found = False

            for s, t, r, a in edges:
                if s == subject and r == predicate:
                    conf = a.get("confidence", 0.5) if a else 0.5
                    if t not in weighted_values:
                        weighted_values[t] = 0.0
                    weighted_values[t] += conf * weight
                    total_weight += weight
                    found = True

            if not found and subject in nodes:
                node_attrs = nodes[subject]
                if predicate in node_attrs:
                    val = str(node_attrs[predicate])
                    if val not in weighted_values:
                        weighted_values[val] = 0.0
                    weighted_values[val] += weight
                    total_weight += weight
                    found = True

            if found:
                slices_matched += 1

        if not weighted_values or total_weight == 0:
            return None

        best_obj = max(weighted_values, key=weighted_values.get)
        agg_conf = weighted_values[best_obj] / total_weight

        if agg_conf < min_confidence:
            return None

        return OverlayResult(
            subject=subject, predicate=predicate, object=best_obj,
            confidence=agg_conf,
            source_slice_id=slice_ids[0],
            aggregation_mode="decay_avg",
            decay_weight=weighted_values[best_obj],
            total_slices_queried=total_slices,
            slices_with_match=slices_matched,
            metadata={
                "all_candidates": dict(sorted(weighted_values.items(), key=lambda x: -x[1])[:5]),
                "total_weight": total_weight,
            },
        )

    def _load_slice_meta(self, slice_id: str) -> Dict[str, Any]:
        import sqlite3
        conn = sqlite3.connect(self.slice_mgr._db_path)
        conn.row_factory = sqlite3.Row
        c = conn.execute(
            "SELECT end_time, node_count, edge_count FROM kg_slices WHERE slice_id=?",
            (slice_id,),
        )
        row = c.fetchone()
        conn.close()
        return dict(row) if row else {}

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "decay_lambda": self.decay_lambda,
            "default_num_slices": self.default_num_slices,
        }


__all__ = [
    "OverlayResult",
    "KGSliceOverlayQuery",
]
