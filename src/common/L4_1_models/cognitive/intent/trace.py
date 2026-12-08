# -*- coding: utf-8 -*-
"""意图痕迹追踪器 — 认知矩阵中的意图状态持久化、衰减与检索

核心职责:
  1. 意图分布持久化存储 — 每轮对话在认知矩阵中留下意图概率向量,
     不因当前轮次归零而丢失上下文
  2. 指数衰减 — 旧意图随时间衰减但不消失, 保留激活残留
     公式: trace[t+1] = trace[t] * (1 - decay_rate) + new_dist * (1 - energy_weight)
  3. 能量调制衰减速度 — 高能量→快变化(衰减快, 接受新意图快),
     低能量→慢变化(衰减慢, 旧意图保持影响力)
  4. 激活阈值检索 — 获取当前高于阈值的活跃意图, 用于:
     - 对话指代消解 ("那个闹钟"→回查trace中活跃的set_alarm)
     - 意图延续推断 (前文提到device_control, 后文"再大点"自动延续)
     - 澄清决策 (无活跃意图→需澄清的可能性高)

与认知矩阵联动:
  - 每次插件执行后, commit()写入当前意图分布
  - 认知矩阵通过 get_active_intents() 获取当前活跃意图用于上下文路由
  - 能量值来自 PluginContext.energy, 影响衰减速度

用法:
  tracer = IntentTraceTracker(num_intents=20, decay_rate=0.15)
  tracer.commit(intent_dist, energy=0.8)
  active = tracer.get_active_intents(threshold=0.1)
  # → [("device_control", 0.45), ("set_alarm", 0.12), ...]
  # 10轮后: [("device_control", 0.18), ...]  # 已衰减但仍激活
"""


from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.modeling.intent_trace_types import IntentTraceSnapshot

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger("IntentTrace")

DEFAULT_DECAY_RATE = 0.15
DEFAULT_ACTIVATION_THRESHOLD = 0.08
MAX_TRACE_HISTORY = 200


@dataclass
class IntentEntity:
    name: str
    category: str
    activation: float = 0.5
    step_stored: int = 0
    params: Dict[str, Any] = field(default_factory=dict)

    def decay(self, rate: float):
        self.activation *= (1.0 - rate)


class IntentTraceTracker(BaseModule):
    """意图痕迹追踪器

    在认知矩阵中维护所有意图类别的衰减痕迹,
    支持基于时间的衰减、能量调制的衰减速度、和阈值激活检索。

    三层结构:
      - traces: 所有意图类别的衰减向量 [num_intents]
      - entities: 已确认实体的衰减表 (用于指代消解)
      - history: 轨迹快照历史 (用于趋势检测)
    """

    def __init__(self, num_intents: int = 20,
                 categories: List[str] = None,
                 decay_rate: float = DEFAULT_DECAY_RATE,
                 activation_threshold: float = DEFAULT_ACTIVATION_THRESHOLD):
        self.num_intents = num_intents
        self.categories = categories or [f"intent_{i}" for i in range(num_intents)]
        self.base_decay_rate = decay_rate
        self.activation_threshold = activation_threshold

        self.traces = np.zeros(num_intents, dtype=np.float32)
        self._raw_counts = np.zeros(num_intents, dtype=np.float32)

        self._entities: Dict[str, IntentEntity] = {}
        self._entity_decay = 0.08

        self._step = 0
        self._history: List[IntentTraceSnapshot] = []
        self._dominant_streak: Dict[str, int] = {}
        self._dominant_streak_min = 3
        self._streak_boost = 0.08

    def commit(self, intent_dist: np.ndarray,
               energy: float = 0.5,
               entities: Dict[str, Any] = None):
        """提交当前轮的意图分布和实体

        Args:
            intent_dist: [num_intents] 意图概率分布
            energy: 认知能量 0~1 (高→衰减快, 低→衰减慢)
            entities: 本次提取的实体 {name: params}
        """
        self._step += 1
        dist = np.atleast_1d(intent_dist).astype(np.float32)[:self.num_intents]

        energy_factor = np.clip(energy * 1.8, 0.3, 1.5)
        effective_decay = self.base_decay_rate * energy_factor

        self.traces = (self.traces * (1.0 - effective_decay)
                        + dist * effective_decay)
        self.traces = np.clip(self.traces, 0.0, 1.0)

        self._raw_counts += (dist > 0.01).astype(np.float32)

        dominant_idx = int(np.argmax(self.traces))
        dominant_name = self.categories[dominant_idx]
        if dominant_name not in self._dominant_streak:
            self._dominant_streak[dominant_name] = 0
        self._dominant_streak[dominant_name] += 1

        for name in list(self._dominant_streak.keys()):
            if name != dominant_name:
                self._dominant_streak[name] = max(0, self._dominant_streak[name] - 2)

        if entities:
            for name, params in (entities.items() if isinstance(entities, dict) else {}):
                if not isinstance(params, dict):
                    params = {"value": params}
                category = self.categories[dominant_idx]
                self._entities[name] = IntentEntity(
                    name=name, category=category,
                    activation=0.8, step_stored=self._step,
                    params=params,
                )

        for ent in list(self._entities.values()):
            ent.decay(self._entity_decay)
            if ent.activation < 0.02:
                del self._entities[ent.name]

    def get_active_intents(self, threshold: float = None
                            ) -> List[Tuple[str, float]]:
        """获取当前激活意图 (>阈值)

        返回按激活度降序排列的活跃意图列表。
        若某意图持续支配超过streak_min步, 会获得额外激活加成。
        """
        thresh = threshold if threshold is not None else self.activation_threshold
        boosted = self.traces.copy()

        for name, streak in self._dominant_streak.items():
            if streak >= self._dominant_streak_min:
                idx = self.categories.index(name)
                boost = min(self._streak_boost * (streak - self._dominant_streak_min + 1), 0.25)
                boosted[idx] += boost

        active = []
        for i, val in enumerate(boosted):
            if val >= thresh:
                active.append((self.categories[i], float(val)))

        active.sort(key=lambda x: -x[1])
        return active

    def get_intent_trace(self, intent_name: str) -> float:
        """获取特定意图的当前痕迹值"""
        if intent_name in self.categories:
            idx = self.categories.index(intent_name)
            return float(self.traces[idx])
        return 0.0

    def get_dominant_intent(self) -> Tuple[str, float]:
        """获取当前占主导地位的意图"""
        boosted = self.traces.copy()
        for name, streak in self._dominant_streak.items():
            if streak >= self._dominant_streak_min:
                idx = self.categories.index(name)
                boosted[idx] += min(self._streak_boost * streak, 0.25)
        dominant_idx = int(np.argmax(boosted))
        return self.categories[dominant_idx], float(boosted[dominant_idx])

    def get_trace_vector(self) -> np.ndarray:
        """获取完整的痕迹向量 (供认知矩阵注入用)"""
        return self.traces.copy()

    def get_candidate_intents(self, top_k: int = 3
                               ) -> List[Tuple[str, float, int]]:
        """获取候选意图: (名称, 激活度, 累计触发次数)"""
        ranked = []
        for i in range(self.num_intents):
            if self._raw_counts[i] > 0:
                ranked.append((
                    self.categories[i],
                    float(self.traces[i]),
                    int(self._raw_counts[i]),
                ))
        ranked.sort(key=lambda x: -x[1])
        return ranked[:top_k]

    def find_entity(self, entity_name: str) -> Optional[IntentEntity]:
        """按名称查找实体 (用于指代消解)"""
        return self._entities.get(entity_name)

    def find_entity_by_category(self, intent_name: str) -> List[IntentEntity]:
        """按意图类别查找关联实体"""
        results = []
        for ent in self._entities.values():
            if ent.category == intent_name:
                results.append(ent)
        results.sort(key=lambda e: -e.activation)
        return results

    def get_entity_params(self, intent_name: str) -> Dict[str, Any]:
        """获取某意图下所有活跃实体的合并参数 (用于补全)"""
        merged = {}
        for ent in self.find_entity_by_category(intent_name):
            if ent.activation > 0.1:
                merged.update(ent.params)
        return merged

    def query_previous_intent(self, steps_back: int = 1) -> Optional[str]:
        """查询前N步的意图 (从历史快照中)"""
        if not self._history:
            return None
        idx = max(0, len(self._history) - steps_back)
        return self._history[idx].dominant_intent if idx < len(self._history) else None

    def capture_snapshot(self, energy: float = 0.5) -> IntentTraceSnapshot:
        import time
        active = self.get_active_intents()
        dom_name, dom_strength = self.get_dominant_intent()
        total = float(np.sum(self.traces))
        snap = IntentTraceSnapshot(
            step=self._step,
            timestamp=time.time(),
            active_intents=active[:5],
            total_activation=round(total, 4),
            dominant_intent=dom_name,
            dominant_strength=round(dom_strength, 4),
            energy=round(energy, 2),
        )
        self._history.append(snap)
        if len(self._history) > MAX_TRACE_HISTORY:
            self._history.pop(0)
        return snap

    def get_stats(self) -> Dict[str, Any]:
        active = self.get_active_intents()
        dom_name, dom_strength = self.get_dominant_intent()
        return {
            "step": self._step,
            "trace_sum": round(float(np.sum(self.traces)), 4),
            "active_count": len(active),
            "active_intents": active[:5],
            "dominant": dom_name,
            "dominant_strength": round(dom_strength, 4),
            "entity_count": len(self._entities),
            "entity_names": list(self._entities.keys())[:10],
            "streaks": {k: v for k, v in self._dominant_streak.items() if v >= 2},
            "snapshots": len(self._history),
        }

    def should_boost(self, intent_name: str) -> bool:
        return self._dominant_streak.get(intent_name, 0) >= self._dominant_streak_min

    def should_trigger_clarification(self, energy: float = 0.5) -> Tuple[bool, str]:
        """判断是否应触发主动澄清

        Returns:
            (should_clarify, reason)
        """
        dom_name, dom_strength = self.get_dominant_intent()
        active = self.get_active_intents()

        if dom_strength < 0.12:
            return True, "no_dominant"
        if len(active) < 1:
            return True, "no_active"
        if energy > 0.75 and dom_strength < 0.30:
            return True, "high_energy_low_confidence"
        if self._step > 5 and dom_strength < 0.20 and len(active) > 3:
            return True, "ambiguous_multi_intent"

        return False, ""

    def reset(self):
        self.traces = np.zeros(self.num_intents, dtype=np.float32)
        self._raw_counts = np.zeros(self.num_intents, dtype=np.float32)
        self._entities.clear()
        self._step = 0
        self._history.clear()
        self._dominant_streak.clear()

    def save(self, path: str):
        np.savez_compressed(
            path,
            traces=self.traces,
            raw_counts=self._raw_counts,
            categories=np.array(self.categories),
            entity_names=np.array(list(self._entities.keys())),
            entity_activations=np.array(
                [e.activation for e in self._entities.values()]),
        )

    @classmethod
    def load(cls, path: str, categories: List[str] = None) -> IntentTraceTracker:
        data = np.load(path, allow_pickle=True)
        cats = (data["categories"].tolist()
                if "categories" in data else categories)
        inst = cls(num_intents=len(cats), categories=cats)
        inst.traces = data["traces"].astype(np.float32)
        if "raw_counts" in data:
            inst._raw_counts = data["raw_counts"].astype(np.float32)
        return inst
