# -*- coding: utf-8 -*-
"""
时序知识增强器 — 有效性窗口 + 实体时间线 + 自动过期
=======================================================

对标 MemPalace 的时序知识图谱:

  MemPalace 能力:
    "temporal entity-relationship graph with validity windows —
     add, query, invalidate, timeline"

  核心特性:
    1. 有效性窗口 (valid_from / valid_until)
    2. 自动过期检测 (is_expired)
    3. 实体演化时间线 (timeline)
    4. 历史快照 (what was known at time T?)
    5. 置信度衰减 (越老越不可信)

  Tiandao 增强:
    在现有 KnowledgeGraph (add_entity/add_relation + confidence/tier) 之上，
    添加时序维度:
      - valid_from/valid_until 时间窗口
      - is_valid(now) 有效性检测
      - expire() 自动过期→降级置信度
      - timeline(entity) 实体演化历史

用法:
  enhancer = TemporalKnowledgeEnhancer(kg)
  enhancer.add_temporal_entity("Python3.12", valid_from=2023, valid_until=2029)
  enhancer.add_temporal_relation("Python3.12", "replaces", "Python3.11",
                                  valid_from=2023)
  enhancer.is_valid("Python3.12")  # True (now < 2029)
  enhancer.timeline("Python")      # [{version:"3.12",from:2023,to:2029}, ...]
"""


from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from common.L1_0_definitions.types.knowledge.temporal_enhancer_types import ValidityReport

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  数据模型
# ═══════════════════════════════════════════════

@dataclass
class TemporalWindow:
    """时序有效性窗口"""
    valid_from: float = 0.0
    valid_until: float = float("inf")  # inf = 永不过期
    confirmed_at: float = 0.0          # 确认时间
    last_checked: float = 0.0          # 上次检查时间
    check_count: int = 0

    def is_valid(self, at_time: float = None) -> bool:
        if at_time is None:
            at_time = time.time()
        return self.valid_from <= at_time <= self.valid_until

    def is_expired(self, at_time: float = None) -> bool:
        return not self.is_valid(at_time)

    def remaining_validity_s(self, at_time: float = None) -> float:
        if at_time is None:
            at_time = time.time()
        return max(0.0, self.valid_until - at_time)

    def remaining_validity_hours(self) -> float:
        return self.remaining_validity_s() / 3600


@dataclass
class TimelineEntry:
    """实体时间线条目"""
    entity: str
    relation: str = ""
    target: str = ""
    valid_from: float = 0.0
    valid_until: float = float("inf")
    confidence: float = 0.5
    snapshot: Dict[str, Any] = field(default_factory=dict)
    recorded_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "entity": self.entity, "relation": self.relation,
            "target": self.target,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "confidence": round(self.confidence, 3),
            "recorded_at": self.recorded_at,
        }


# ═══════════════════════════════════════════════
#  TemporalKnowledgeEnhancer
# ═══════════════════════════════════════════════

class TemporalKnowledgeEnhancer:
    """时序知识增强器 — 对标 MemPalace 时序 KG

    在现有 KnowledgeGraph 之上添加:
      - 时间有效性窗口
      - 自动过期 + 置信度衰减
      - 实体演化时间线
      - 历史快照查询
    """

    _CONFIDENCE_DECAY_RATE = 0.05  # 每过期一天衰减 5%
    _DEFAULT_VALIDITY_YEARS = 5.0  # 默认有效期5年

    def __init__(self, knowledge_graph=None,
                  default_validity_s: float = None):
        self._kg = knowledge_graph
        self._default_validity = default_validity_s or (
            self._DEFAULT_VALIDITY_YEARS * 365.25 * 86400
        )

        # 实体 → 时序窗口
        self._entity_windows: Dict[str, TemporalWindow] = {}
        # 关系 → 时序窗口 (source,relation,target) → window
        self._relation_windows: Dict[Tuple[str, str, str], TemporalWindow] = {}
        # 实体 → 时间线
        self._timelines: Dict[str, List[TimelineEntry]] = defaultdict(list)
        # 过期历史
        self._expiry_log: deque = deque(maxlen=500)

        self._check_count = 0

    def add_temporal_entity(self, entity: str,
                              valid_from: float = None,
                              valid_until: float = None,
                              attributes: Dict = None) -> bool:
        """添加带时序窗口的实体 — 对标 MemPalace KG add+validity"""
        now = time.time()

        if valid_from is None:
            valid_from = now
        if valid_until is None:
            valid_until = now + self._default_validity

        window = TemporalWindow(
            valid_from=valid_from, valid_until=valid_until,
            confirmed_at=now,
        )
        self._entity_windows[entity] = window

        attrs = attributes or {}
        attrs["valid_from"] = valid_from
        attrs["valid_until"] = valid_until
        attrs["temporal_enhanced"] = True

        if self._kg:
            self._kg.add_entity(entity, attrs)

        # 记录时间线
        self._timelines[entity].append(TimelineEntry(
            entity=entity, valid_from=valid_from, valid_until=valid_until,
            confidence=1.0, snapshot=attrs,
        ))

        return True

    def add_temporal_relation(self, source: str, relation: str,
                                target: str,
                                valid_from: float = None,
                                valid_until: float = None) -> bool:
        """添加带时序窗口的关系"""
        now = time.time()

        if valid_from is None:
            valid_from = now
        if valid_until is None:
            valid_until = now + self._default_validity

        key = (source, relation, target)
        window = TemporalWindow(
            valid_from=valid_from, valid_until=valid_until,
            confirmed_at=now,
        )
        self._relation_windows[key] = window

        if self._kg:
            self._kg.add_relation(source, relation, target)

        self._timelines[source].append(TimelineEntry(
            entity=source, relation=relation, target=target,
            valid_from=valid_from, valid_until=valid_until,
        ))
        self._timelines[target].append(TimelineEntry(
            entity=target, relation=f"<-{relation}", target=source,
            valid_from=valid_from, valid_until=valid_until,
        ))

        return True

    def is_valid(self, entity: str, at_time: float = None) -> bool:
        """检查实体是否有效"""
        window = self._entity_windows.get(entity)
        if not window:
            return True  # 无窗口 = 永久有效
        return window.is_valid(at_time)

    def is_relation_valid(self, source: str, relation: str,
                            target: str, at_time: float = None) -> bool:
        """检查关系是否有效"""
        key = (source, relation, target)
        window = self._relation_windows.get(key)
        if not window:
            return self.is_valid(source, at_time) and self.is_valid(target, at_time)
        return window.is_valid(at_time)

    def check_validity(self, entity: str) -> ValidityReport:
        """获取实体的有效性报告"""
        self._check_count += 1
        window = self._entity_windows.get(entity)
        now = time.time()

        if not window:
            return ValidityReport(
                entity=entity, is_valid=True, is_expired=False,
                valid_window=TemporalWindow(),
                confidence_decayed=1.0, original_confidence=1.0,
                recommendation="no temporal window — permanent",
            )

        window.last_checked = now
        window.check_count += 1
        is_ok = window.is_valid(now)

        orig_conf = 1.0
        if self._kg:
            orig_conf = self._kg.get_edge_confidence(
                entity, "exists", entity
            )

        decayed = 1.0
        if window.is_expired(now):
            hours_expired = max(0, (now - window.valid_until) / 3600)
            days_expired = hours_expired / 24
            decayed = max(0.01, 1.0 - self._CONFIDENCE_DECAY_RATE * days_expired)
            self._expiry_log.append({
                "entity": entity, "expired_at": now,
                "was_valid_until": window.valid_until,
                "days_expired": round(days_expired, 1),
                "confidence_decayed": round(decayed, 3),
            })

        if is_ok:
            rec = "valid"
        elif days_expired := (now - window.valid_until) / 86400 < 30:
            rec = "recently_expired — review before use"
        else:
            rec = "expired — replace or delete"

        return ValidityReport(
            entity=entity, is_valid=is_ok, is_expired=not is_ok,
            valid_window=window,
            confidence_decayed=round(decayed, 4),
            original_confidence=round(orig_conf, 4),
            recommendation=rec,
        )

    def timeline(self, entity: str,
                  limit: int = 20) -> List[TimelineEntry]:
        """获取实体的演化时间线 — 对标 MemPalace timeline()

        Returns:
            按时间排序的时间线条目列表
        """
        entries = self._timelines.get(entity, [])
        entries.sort(key=lambda e: e.valid_from)
        return entries[-limit:]

    def invalidate(self, entity: str, at_time: float = None) -> bool:
        """立即使实体过期"""
        window = self._entity_windows.get(entity)
        if window:
            window.valid_until = at_time or time.time()
            return True
        return False

    def extend_validity(self, entity: str,
                         additional_s: float = None) -> bool:
        """延长实体有效期"""
        window = self._entity_windows.get(entity)
        if window:
            window.valid_until += additional_s or self._default_validity
            return True
        return False

    def snapshot_at(self, at_time: float) -> Dict[str, Any]:
        """某时间点的知识快照 — 对标 MemPalace 历史查询

        Returns:
            {valid_entities, valid_relations, expired_entities, ...}
        """
        valid_entities = [
            e for e, w in self._entity_windows.items()
            if w.is_valid(at_time)
        ]
        expired = [
            e for e, w in self._entity_windows.items()
            if w.is_expired(at_time)
        ]

        valid_relations = [
            k for k, w in self._relation_windows.items()
            if w.is_valid(at_time)
        ]

        return {
            "at_time": at_time,
            "n_valid_entities": len(valid_entities),
            "n_expired_entities": len(expired),
            "n_valid_relations": len(valid_relations),
            "valid_entities": valid_entities[:50],
            "expired_entities": expired[:50],
        }

    def sweep_expired(self) -> List[str]:
        """清理所有过期实体 — 对标 MemPalace 自动清理

        Returns:
            被标记为过期的实体列表
        """
        now = time.time()
        expired = []

        for entity, window in list(self._entity_windows.items()):
            if window.is_expired(now):
                expired.append(entity)
                self._expiry_log.append({
                    "entity": entity, "expired_at": now,
                    "was_valid_until": window.valid_until,
                    "confidence_decayed": round(
                        max(0.01, 1.0 - self._CONFIDENCE_DECAY_RATE * max(0, (now - window.valid_until) / 86400)), 3
                    ),
                })

        return expired

    def get_expiry_statistics(self) -> Dict[str, Any]:
        """过期统计"""
        now = time.time()
        valid_count = sum(
            1 for w in self._entity_windows.values()
            if w.is_valid(now)
        )
        expired_count = len(self._entity_windows) - valid_count
        near_expiry = sum(
            1 for w in self._entity_windows.values()
            if w.is_valid(now) and w.remaining_validity_hours() < 24 * 30
        )

        return {
            "total_entities_with_window": len(self._entity_windows),
            "valid": valid_count,
            "expired": expired_count,
            "near_expiry_30d": near_expiry,
            "recent_expiries": list(self._expiry_log)[-10:],
            "check_count": self._check_count,
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "n_entities_tracked": len(self._entity_windows),
            "n_relations_tracked": len(self._relation_windows),
            "n_timeline_entries": sum(len(tl) for tl in self._timelines.values()),
            "check_count": self._check_count,
            "expiry_count": len(self._expiry_log),
        }


__all__ = [
    "TemporalKnowledgeEnhancer", "TemporalWindow",
    "TimelineEntry", "ValidityReport",
]
