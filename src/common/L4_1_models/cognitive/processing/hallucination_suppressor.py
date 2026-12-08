# -*- coding: utf-8 -*-
"""时空约束注意力反幻觉引擎 — 事实-事件-时间三维坐标注入自注意力

核心理念:
  传统自注意力 Attention = softmax(QK^T/√d) * V
  升级后: S_ij = (Q_i·K_j) + λ_t·time_compat(t_i,t_j) + λ_e·event_compat(e_i,e_j) + λ_f·fact_compat(f_i,f_j)

三维坐标作用:
  事实轴 → 与天书知识图谱对齐, 置信度/来源/验证状态 → 抑制认知幻觉
  事件轴 → 事件链一致性检查, 因果/参与者/顺序 → 抑制生成幻觉
  时间轴 → 时间距离高斯衰减, 版本标注 → 抑制时间错乱导致的认知幻觉

七层防线定位:
  L1 感知过滤 → L2 三线验证 → L3 双向闭环 → L4 幻觉专项 → **L4.5 时空约束(本模块)** → L5 安全编排 → L6 动作校验 → L7 元认知
"""

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = get_logger("anti_hallucination")

from common.L3_0_base import BaseModule
from ._types import FactNode, EventRecord


class EventConsistencyStack(BaseModule):
    """事件一致性栈 — 生成过程中维护事件链，检测矛盾

    在生成新句子时检查是否与栈中的信息矛盾:
      - 时间顺序倒置
      - 主体冲突
      - 因果关系断裂
    """

    def __init__(self, max_events: int = 100):
        self._events: deque[EventRecord] = deque(maxlen=max_events)
        self._lock = threading.RLock()
        self._total_events: int = 0
        self._contradictions_detected: int = 0
        self._last_contradiction: str = ""
        self._event_index: Dict[str, List[int]] = {}

    def push(self, event: EventRecord) -> EventRecord:
        with self._lock:
            self._events.append(event)
            self._total_events += 1
            for p_id in event.participants:
                self._event_index.setdefault(p_id, []).append(len(self._events) - 1)
        return event

    def check_consistency(self, event: EventRecord) -> Tuple[bool, List[str]]:
        """检查新事件与栈的时空一致性

        Returns:
            (is_consistent, list_of_conflicts)
        """
        conflicts: List[str] = []
        with self._lock:
            if len(self._events) == 0:
                return True, conflicts

            last_ev = self._events[-1]

            if last_ev.tick > event.tick:
                conflicts.append(
                    f"时间倒置: 新事件tick={event.tick} < 上一事件tick={last_ev.tick}")

            for p_id in event.participants:
                if p_id in self._event_index:
                    for idx in self._event_index[p_id][-3:]:
                        old_ev = self._events[idx]
                        if (old_ev.event_type == event.event_type
                                and old_ev.tick > event.tick - 5):
                            conflicts.append(
                                f"主体重复: {p_id} 在短时间内(tick={old_ev.tick})已发生类似事件'{old_ev.event_type}'")

            if event.predecessor and last_ev.event_id != event.predecessor:
                conflicts.append(
                    f"因果断裂: 新事件声称前驱={event.predecessor}, 但上一事件是{last_ev.event_id}")

            if conflicts:
                self._contradictions_detected += 1
                self._last_contradiction = "; ".join(conflicts)

        return len(conflicts) == 0, conflicts

    def pop(self) -> Optional[EventRecord]:
        with self._lock:
            if self._events:
                return self._events.pop()
        return None

    def get_context_window(self, n: int = 10) -> List[EventRecord]:
        with self._lock:
            return list(self._events)[-n:]

    def get_participant_history(self, participant_id: str, limit: int = 5
                                 ) -> List[EventRecord]:
        with self._lock:
            if participant_id not in self._event_index:
                return []
            indices = self._event_index[participant_id][-limit:]
            return [self._events[i] for i in indices]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_events": self._total_events,
                "stack_len": len(self._events),
                "contradictions": self._contradictions_detected,
                "last_contradiction": self._last_contradiction[:200],
                "active_participants": len(self._event_index),
            }


class SpatiotemporalAttentionBias(BaseModule):
    """时空约束注意力偏置 — 为自注意力分数矩阵添加三维兼容性偏置

    公式:
      S_ij = (Q_i·K_j) + λ_t·time_compat(t_i,t_j) + λ_e·event_compat(e_i,e_j) + λ_f·fact_compat(f_i,f_j)

    每个 compatibility 函数返回 [-1, 1] 范围的值:
      +1: 强兼容 (时间接近/同事件/同事实源)
       0: 中性
      -1: 强非兼容 (时间远离/事件冲突/事实矛盾)
    """

    def __init__(self, lambda_time: float = 0.3, lambda_event: float = 0.2,
                  lambda_fact: float = 0.4, time_sigma: float = 10.0):
        self._lambda_t = float(lambda_time)
        self._lambda_e = float(lambda_event)
        self._lambda_f = float(lambda_fact)
        self._time_sigma = time_sigma
        self._lock = threading.RLock()
        self._bias_count: int = 0
        self._tianshu: Optional[Any] = None
        self._chronology: Optional[Any] = None

    def bind_tianshu(self, tianshu: Any) -> None:
        self._tianshu = tianshu

    def bind_chronology(self, chronology: Any) -> None:
        self._chronology = chronology

    def compute_bias_matrix(self, num_tokens: int,
                             time_tags: Optional[List[float]] = None,
                             event_tags: Optional[List[str]] = None,
                             fact_ids: Optional[List[str]] = None
                             ) -> np.ndarray:
        """计算完整的时空兼容性偏置矩阵

        Args:
            num_tokens: token 数量
            time_tags: 每个 token 的时间标签 (JDN/Float)
            event_tags: 每个 token 的事件ID
            fact_ids: 每个 token 的事实ID (对应天书实体)

        Returns:
            bias_matrix: shape=(num_tokens, num_tokens), 每元素在[-3, 3]范围
        """
        bias = np.zeros((num_tokens, num_tokens), dtype=np.float32)

        if time_tags is not None and len(time_tags) == num_tokens:
            bias += self._lambda_t * self._time_compatibility(time_tags)

        if event_tags is not None and len(event_tags) == num_tokens:
            bias += self._lambda_e * self._event_compatibility(event_tags)

        if fact_ids is not None and len(fact_ids) == num_tokens:
            bias += self._lambda_f * self._fact_compatibility(fact_ids)

        self._bias_count += 1
        return bias

    def _time_compatibility(self, time_tags: List[float]) -> np.ndarray:
        len(time_tags)
        times = np.array(time_tags, dtype=np.float32)
        diffs = np.abs(times.reshape(-1, 1) - times.reshape(1, -1))
        compat = np.exp(-diffs ** 2 / (2.0 * self._time_sigma ** 2))
        return compat * 2.0 - 1.0

    def _event_compatibility(self, event_tags: List[str]) -> np.ndarray:
        n = len(event_tags)
        compat = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if not event_tags[i] or not event_tags[j]:
                    compat[i, j] = 0.0
                elif event_tags[i] == event_tags[j]:
                    compat[i, j] = 1.0
                else:
                    compat[i, j] = -0.5
        return compat

    def _fact_compatibility(self, fact_ids: List[str]) -> np.ndarray:
        n = len(fact_ids)
        compat = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                fid_i, fid_j = fact_ids[i], fact_ids[j]
                if not fid_i or not fid_j:
                    compat[i, j] = 0.0
                elif fid_i == fid_j:
                    compat[i, j] = 1.0
                else:
                    score = self._check_fact_relation(fid_i, fid_j)
                    compat[i, j] = score
        return compat

    def _check_fact_relation(self, fid1: str, fid2: str) -> float:
        """通过天书检查两个事实是否存在已知关系"""
        if self._tianshu is None:
            return 0.0
        try:
            e1 = self._tianshu.storage.find_entity_by_name(fid1)
            e2 = self._tianshu.storage.find_entity_by_name(fid2)
            if e1 and e2:
                eid1 = e1.get("id", fid1)
                rels = self._tianshu.storage.get_relations_of(eid1)
                for r in rels:
                    other = r["object"] if r["subject"] == eid1 else r["subject"]
                    if other == e2.get("id", fid2):
                        return 0.6 if r.get("predicate") == "is_a" else 0.4
        except Exception as e:
            logger.debug("_check_fact_relation 执行失败: %s", e)
            import traceback; import logging
            get_logger("hallucination_suppressor").debug('skip: %s', traceback.format_exc()[-120:])
        return 0.0

    def apply_bias_to_scores(self, attention_scores: np.ndarray,
                              bias: np.ndarray) -> np.ndarray:
        n = attention_scores.shape[0]
        scores = attention_scores[:n, :n] + bias[:n, :n]
        return scores

    def get_stats(self) -> Dict[str, Any]:
        return {
            "lambda_time": self._lambda_t, "lambda_event": self._lambda_e,
            "lambda_fact": self._lambda_f, "time_sigma": self._time_sigma,
            "bias_count": self._bias_count,
            "tianshu_bound": self._tianshu is not None,
            "chronology_bound": self._chronology is not None,
        }


class HallucinationSuppressor(BaseModule):
    """幻觉抑制器 — 三重约束 (事实轴+事件轴+时间轴) 注入自注意力

    三抑制策略:
      cognitive: 生成前在天书验证 → 不存在/低置信度 → 触发反思或标记"未验证"
      statistical: 用事实向量修正注意力权重 → 抑制虚假共现 (如"医生→男性")
      generative: 事件栈 + 时空兼容性偏置 → 确保生成内容与已知事实兼容

    指标:
      - fact_checked: 天书验证调用次数
      - bias_applied: 时空偏置应用次数
      - blocks: 幻觉阻断次数
      - time_contradictions: 时间矛盾数
      - event_contradictions: 事件矛盾数
    """

    def __init__(self, lambda_time: float = 0.3, lambda_event: float = 0.2,
                  lambda_fact: float = 0.4, time_sigma: float = 10.0):
        self._attention_bias = SpatiotemporalAttentionBias(
            lambda_time=lambda_time, lambda_event=lambda_event,
            lambda_fact=lambda_fact, time_sigma=time_sigma)
        self._event_stack = EventConsistencyStack(max_events=100)
        self._lock = threading.RLock()
        self._stats = {
            "fact_checked": 0, "bias_applied": 0, "blocks": 0,
            "time_contradictions": 0, "event_contradictions": 0,
        }
        self._fact_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def bind_tianshu(self, tianshu: Any) -> None:
        self._attention_bias.bind_tianshu(tianshu)
        self._tianshu = tianshu

    @property
    def attention_bias(self) -> SpatiotemporalAttentionBias:
        return self._attention_bias

    @property
    def event_stack(self) -> EventConsistencyStack:
        return self._event_stack

    def verify_fact(self, statement: str, entity_id: str = "",
                     attribute: str = "", expected_value: Any = None
                     ) -> Dict[str, Any]:
        """事实验证 — 在天书中查询，对抗认知幻觉

        Returns:
            {verified: bool, confidence: float, in_kg: bool, note: str, source: str, verified_at: float}
        """
        with self._lock:
            self._stats["fact_checked"] += 1

        result: Dict[str, Any] = {
            "verified": False, "confidence": 0.0, "in_kg": False,
            "note": "", "source": "none", "verified_at": time.time(),
            "statement": statement[:200],
        }

        if not hasattr(self, '_tianshu') or self._tianshu is None:
            result["note"] = "天书未绑定"
            return result

        try:
            eid = entity_id or statement.split()[0].lower()
            ent = self._tianshu.storage.find_entity_by_name(eid)
            if ent:
                result["in_kg"] = True
                result["entity"] = ent.get("name", eid)

                if attribute:
                    rels = self._tianshu.storage.get_relations_of(
                        ent["id"], predicate=attribute)
                    values = [r["object"] for r in rels]
                    if values:
                        result["verified"] = True
                        result["confidence"] = max(
                            r.get("confidence", 0.5) for r in rels)
                        result["source"] = max(
                            rels, key=lambda r: r.get("confidence", 0)).get("source", "kg")
                        result["note"] = f"天书确认: {eid} {attribute} {values[0]}"
                    else:
                        result["note"] = f"实体{eid}存在但无'{attribute}'关系"
                        result["confidence"] = 0.3
                else:
                    result["verified"] = True
                    result["confidence"] = ent.get("confidence", 0.5)
                    result["source"] = ent.get("source", "kg")
                    result["note"] = f"天书实体确认: {eid}"
            else:
                result["note"] = f"实体{eid}不在天书中"
                result["confidence"] = 0.0
        except Exception as e:
            result["note"] = f"验证异常: {e}"

        cache_key = f"{entity_id}:{attribute}:{expected_value}"
        self._fact_cache[cache_key] = result

        if not result["verified"] and result["confidence"] < 0.3:
            self._stats["blocks"] += 1

        return result

    def suppress_statistical_bias(self, attention_scores: np.ndarray,
                                   bias_vector: np.ndarray,
                                   token_indices: Optional[List[int]] = None
                                   ) -> np.ndarray:
        """统计幻觉抑制 — 用事实向量修正注意力权重

        bias_vector: 保护属性的反偏置向量 (如性别、种族的去偏置信号)
        token_indices: 要抑制的token索引
        """
        self._stats["bias_applied"] += 1
        bias = np.asarray(bias_vector, dtype=np.float32).ravel()

        if token_indices is None:
            token_indices = list(range(len(bias)))

        for idx in token_indices:
            if idx < attention_scores.shape[0] and idx < len(bias):
                magnitude = float(np.clip(abs(bias[idx]), 0.0, 1.0))

                if bias[idx] > 0:
                    attention_scores[idx, :] *= (1.0 - magnitude * 0.5)
                    attention_scores[:, idx] *= (1.0 - magnitude * 0.5)

        return attention_scores

    def check_generation_safety(self, event: EventRecord) -> Dict[str, Any]:
        """生成前安全检查 — 事件一致性 + 事实验证

        Returns:
            {safe: bool, conflicts: [], warnings: [], allowed: bool}
        """
        result: Dict[str, Any] = {
            "safe": True, "conflicts": [], "warnings": [], "allowed": True,
        }

        is_consistent, conflicts = self._event_stack.check_consistency(event)
        if not is_consistent:
            result["safe"] = False
            result["conflicts"] = conflicts
            self._stats["event_contradictions"] += 1

        for p_id in event.participants:
            if p_id:
                fact_check = self.verify_fact(
                    f"{p_id}_{event.event_type}", entity_id=p_id)
                if not fact_check["verified"] and fact_check["confidence"] < 0.3:
                    result["warnings"].append(
                        f"参与者{p_id}在天书中未验证 (置信度={fact_check['confidence']:.2f})")

        if not result["safe"]:
            result["allowed"] = False
            self._stats["blocks"] += 1

        self._event_stack.push(event)
        return result

    def compute_attention_guard(self, num_tokens: int,
                                 time_tags: Optional[List[float]] = None,
                                 event_tags: Optional[List[str]] = None,
                                 fact_ids: Optional[List[str]] = None
                                 ) -> np.ndarray:
        """计算注意力守卫矩阵 — 供上层注意力机制调用"""
        return self._attention_bias.compute_bias_matrix(
            num_tokens, time_tags=time_tags, event_tags=event_tags,
            fact_ids=fact_ids)

    def get_stats(self) -> Dict[str, Any]:
        return {
            **self._stats,
            "attention_bias": self._attention_bias.get_stats(),
            "event_stack": self._event_stack.get_stats(),
            "cache_size": len(self._fact_cache),
        }


def demo_suppressor():
    print("=" * 60)
    print("  🔍 天道系统 - 时空约束注意力反幻觉引擎演示")
    print("=" * 60)

    sup = HallucinationSuppressor(lambda_time=0.3, lambda_event=0.2,
                                     lambda_fact=0.4, time_sigma=10.0)

    print("\n🧩 1. 时空偏置矩阵 (5 tokens):")
    bias = sup.compute_attention_guard(
        num_tokens=5,
        time_tags=[0.0, 1.0, 2.0, 10.0, 50.0],
        event_tags=["e1", "e1", "e1", "e2", "e2"],
        fact_ids=["苹果", "苹果", "水果", "颜色", "红色"])
    print(f"   形状={bias.shape}")
    print(f"   同事实 e1 兼容性: {bias[0,1]:+.2f}")
    print(f"   异事件 e1↔e2: {bias[1,3]:+.2f}")
    print(f"   远时间 0↔50: {bias[0,4]:+.2f}")

    print("\n📋 2. 事件栈一致性检查:")
    e1 = EventRecord(event_id="ev1", event_type="move", participants=["苹果", "厨房"],
                     tick=1)
    e2 = EventRecord(event_id="ev2", event_type="move", participants=["苹果", "冰箱"],
                     tick=2, predecessor="ev1")
    e3 = EventRecord(event_id="ev3", event_type="move", participants=["苹果", "客厅"],
                     tick=0)

    r1 = sup.check_generation_safety(e1)
    print(f"   push ev1: safe={r1['safe']} conflicts={r1['conflicts']}")
    r2 = sup.check_generation_safety(e2)
    print(f"   push ev2: safe={r2['safe']} conflicts={r2['conflicts']}")
    r3 = sup.check_generation_safety(e3)
    print(f"   push ev3(tick倒退): safe={r3['safe']} conflicts={r3['conflicts']}")

    print(f"\n📊 统计: {sup.get_stats()}")
    print("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_suppressor()
