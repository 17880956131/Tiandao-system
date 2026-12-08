# -*- coding: utf-8 -*-
"""天牢 — 动态安全算法分析器

累犯模式识别、隔离区容量预测、违规关联聚类。
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.security_types import ThreatSeverity

logger = __import__("logging").getLogger(__name__)


@dataclass
class RecidivismReport:
    """累犯分析报告"""
    entity_id: str
    total_violations: int = 0
    frequency_per_hour: float = 0.0
    avg_interval_hours: float = 0.0
    recidivism_score: float = 0.0
    is_recidivist: bool = False
    adaptive_decay: float = 0.0
    threat_intel_multiplier: float = 1.0
    risk_level: str = "low"


@dataclass
class ClusterGroup:
    """违规聚类组"""
    cluster_id: int
    entity_ids: List[str]
    avg_similarity: float = 0.0
    common_patterns: List[str] = field(default_factory=list)


_THREAT_SOURCE_RISK: Dict[str, float] = {
    "internal": 1.0, "external_known": 1.5, "tor_exit_node": 2.0,
    "botnet_c2": 2.5, "apt_tagged": 3.0, "zero_day_source": 4.0,
}
_BASE_DECAY: Dict[str, float] = {
    "low": 5.0, "medium": 20.0, "high": 50.0, "critical": 100.0,
}


class RecidivismDetector(BaseModule):
    """累犯模式检测 — 违规时间序列分析与自适应信用衰减"""
    _tiandao_meta = {
        "name": "recidivism_detector",
        "brain_region": "ventral_striatum_punishment",
        "brain_function": "腹侧纹状体 — 累犯模式检测与自适应信用衰减",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "analyze",
        "description": "违规时间序列分析与自适应信用衰减",
    }

    def __init__(self, name: str = "recidivism_detector",
                 config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._violation_history: Dict[str, List[float]] = defaultdict(list)
        self._threat_intel: Dict[str, str] = {}
        self._recidivism_threshold: float = float(
            self.config.get("recidivism_threshold", 0.5))
        self._analysis_window_hours: float = float(
            self.config.get("analysis_window_hours", 720.0))

    def record_violation(self, entity_id: str, severity: str,
                         threat_source: str = "internal",
                         timestamp: float = None) -> None:
        ts = timestamp or time.time()
        self._violation_history[entity_id].append(ts)
        if threat_source != "internal":
            self._threat_intel[entity_id] = threat_source

    def analyze(self, entity_id: str) -> RecidivismReport:
        timestamps = sorted(self._violation_history.get(entity_id, []))
        report = RecidivismReport(entity_id=entity_id,
                                  total_violations=len(timestamps))
        if len(timestamps) < 2:
            return report

        cutoff = time.time() - self._analysis_window_hours * 3600
        recent_ts = [t for t in timestamps if t >= cutoff]
        if len(recent_ts) < 2:
            return report

        intervals = [(recent_ts[i + 1] - recent_ts[i]) / 3600.0
                     for i in range(len(recent_ts) - 1)]
        total_hours = (recent_ts[-1] - recent_ts[0]) / 3600.0
        if total_hours > 0:
            report.frequency_per_hour = len(recent_ts) / total_hours
        if intervals:
            report.avg_interval_hours = sum(intervals) / len(intervals)

        recency_bonus = (
            min(1.0, 24.0 / max(report.avg_interval_hours, 0.001))
            if report.avg_interval_hours > 0 else 1.0)
        freq_score = min(1.0, report.frequency_per_hour)
        count_score = min(1.0, len(recent_ts) / 10.0)
        report.recidivism_score = (
            freq_score * 0.4 + count_score * 0.3 + recency_bonus * 0.3)

        threat_source = self._threat_intel.get(entity_id, "internal")
        report.threat_intel_multiplier = _THREAT_SOURCE_RISK.get(
            threat_source, 1.0)
        report.adaptive_decay = self.get_adaptive_decay(entity_id)
        report.is_recidivist = (
            report.recidivism_score >= self._recidivism_threshold)

        if report.recidivism_score >= 0.8:
            report.risk_level = "critical"
        elif report.recidivism_score >= 0.5:
            report.risk_level = "high"
        elif report.recidivism_score >= 0.3:
            report.risk_level = "medium"
        else:
            report.risk_level = "low"
        return report

    def get_adaptive_decay(self, entity_id: str) -> float:
        timestamps = self._violation_history.get(entity_id, [])
        if not timestamps:
            return _BASE_DECAY["medium"]

        cutoff = time.time() - self._analysis_window_hours * 3600
        recent_count = sum(1 for t in timestamps if t >= cutoff)

        if recent_count >= 10:
            base_severity = "critical"
        elif recent_count >= 5:
            base_severity = "high"
        elif recent_count >= 3:
            base_severity = "medium"
        else:
            base_severity = "low"

        base_decay = _BASE_DECAY.get(base_severity, 20.0)
        threat_source = self._threat_intel.get(entity_id, "internal")
        multiplier = _THREAT_SOURCE_RISK.get(threat_source, 1.0)

        recency_factor = 1.0
        recent_ts = [t for t in timestamps if t >= cutoff]
        if len(recent_ts) >= 2:
            intervals = [(recent_ts[i + 1] - recent_ts[i]) / 3600.0
                         for i in range(len(recent_ts) - 1)]
            avg_interval = sum(intervals) / len(intervals)
            if avg_interval < 1.0:
                recency_factor = 2.0
            elif avg_interval < 6.0:
                recency_factor = 1.5

        return base_decay * multiplier * recency_factor

    def _reset(self) -> None:
        self._violation_history.clear()
        self._threat_intel.clear()


class CapacityPredictor(BaseModule):
    """隔离区容量预测 — 线性回归预测溢出时间"""
    _tiandao_meta = {
        "name": "capacity_predictor",
        "brain_region": "dorsal_striatum_capacity",
        "brain_function": "背侧纹状体 — 隔离区容量预测与违规聚类",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "predict_capacity",
        "description": "隔离区容量预测与违规关联聚类",
    }

    def __init__(self, name: str = "capacity_predictor",
                 config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._capacity_max: int = int(self.config.get("capacity_max", 1000))
        self._snapshots: List[Tuple[float, int]] = []
        self._warning_ratio: float = float(
            self.config.get("warning_ratio", 0.8))

    def record_snapshot(self, count: int, timestamp: float = None) -> None:
        ts = timestamp or time.time()
        self._snapshots.append((ts, count))
        max_history = int(self.config.get("snapshot_max_history", 200))
        if len(self._snapshots) > max_history:
            self._snapshots = self._snapshots[-max_history:]

    def predict_overflow(self) -> Tuple[float, str]:
        if len(self._snapshots) < 3:
            return (-1.0, "insufficient_data")

        current_count = self._snapshots[-1][1]
        if current_count >= self._capacity_max:
            return (0.0, "overflow")

        times = np.array([s[0] for s in self._snapshots], dtype=np.float64)
        counts = np.array([s[1] for s in self._snapshots], dtype=np.float64)
        days = (times - times[0]) / 86400.0

        n = len(days)
        sx = np.sum(days)
        sy = np.sum(counts)
        sxy = np.sum(days * counts)
        sx2 = np.sum(days * days)
        den = n * sx2 - sx * sx
        if abs(den) < 1e-10:
            return (-1.0, "insufficient_data")

        slope = (n * sxy - sx * sy) / den
        if slope <= 0:
            return (-1.0, "stable_or_declining")

        intercept = (sy - slope * sx) / n
        days_until_full = max(0.0, (self._capacity_max - intercept) / slope)

        if current_count >= self._capacity_max * self._warning_ratio:
            warning_level = "critical"
        elif current_count >= self._capacity_max * 0.5:
            warning_level = "high"
        elif slope > 10.0:
            warning_level = "medium"
        else:
            warning_level = "low"

        return (round(days_until_full, 2), warning_level)

    def _reset(self) -> None:
        self._snapshots.clear()


class ViolationCluster(BaseModule):
    """违规关联聚类 — Jaccard 相似度分析"""

    def __init__(self, name: str = "violation_cluster",
                 config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._entity_patterns: Dict[str, Set[str]] = {}
        self._similarity_threshold: float = float(
            self.config.get("similarity_threshold", 0.3))
        self._min_cluster_size: int = int(
            self.config.get("min_cluster_size", 2))

    def register_entity(self, entity_id: str,
                        violation_types: List[str]) -> None:
        self._entity_patterns[entity_id] = set(violation_types)

    def _jaccard(self, a: Set[str], b: Set[str]) -> float:
        if not a and not b:
            return 0.0
        inter = len(a & b)
        union = len(a | b)
        return inter / union if union > 0 else 0.0

    def _common_patterns(self, entity_ids: List[str]) -> List[str]:
        sets = [self._entity_patterns[eid] for eid in entity_ids
                if eid in self._entity_patterns]
        if not sets:
            return []
        common = sets[0].copy()
        for s in sets[1:]:
            common &= s
        return sorted(common)

    def cluster_violations(self,
                           entities: List[str] = None) -> List[ClusterGroup]:
        entity_list = entities or list(self._entity_patterns.keys())
        if len(entity_list) < self._min_cluster_size:
            return []

        adjacency: Dict[str, Set[str]] = defaultdict(set)
        for i in range(len(entity_list)):
            for j in range(i + 1, len(entity_list)):
                a, b = entity_list[i], entity_list[j]
                sim = self._jaccard(
                    self._entity_patterns.get(a, set()),
                    self._entity_patterns.get(b, set()))
                if sim >= self._similarity_threshold:
                    adjacency[a].add(b)
                    adjacency[b].add(a)

        visited: Set[str] = set()
        clusters: List[ClusterGroup] = []
        for eid in entity_list:
            if eid in visited:
                continue
            comp = self._bfs(eid, adjacency)
            if len(comp) < self._min_cluster_size:
                visited.add(eid)
                continue
            visited.update(comp)
            comp_list = list(comp)
            n_pairs = len(comp_list) * (len(comp_list) - 1) / 2
            total_sim = 0.0
            for pi in range(len(comp_list)):
                for pj in range(pi + 1, len(comp_list)):
                    total_sim += self._jaccard(
                        self._entity_patterns.get(comp_list[pi], set()),
                        self._entity_patterns.get(comp_list[pj], set()))
            clusters.append(ClusterGroup(
                cluster_id=len(clusters), entity_ids=comp_list,
                avg_similarity=round(total_sim / n_pairs, 3)
                if n_pairs > 0 else 0.0,
                common_patterns=self._common_patterns(comp_list),
            ))
        return clusters

    def _bfs(self, start: str,
             adjacency: Dict[str, Set[str]]) -> Set[str]:
        queue, component = [start], {start}
        while queue:
            node = queue.pop(0)
            for nb in adjacency.get(node, set()):
                if nb not in component:
                    component.add(nb)
                    queue.append(nb)
        return component

    def _reset(self) -> None:
        self._entity_patterns.clear()
