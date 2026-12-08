# -*- coding: utf-8 -*-
import numpy as np
import time
import uuid
from typing import Dict, Tuple, Optional, Any, List, Callable
import logging
from common.L1_0_definitions.brand import get_logger

from ..slice.feature import FeatureSlice, SliceStorage, SliceType
from .event import (
    WebLearningEvent, WebLearningStorage, WebLearningStatus, KnowledgeSource, KnowledgeTriple
)

from common.L3_0_base import BaseModule


class WebLearningEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。WebLearningEngine是联网预训练引擎(L3)，五阶段流水线：TRIGGER→FETCH→EXTRACT→INJECT→ALIGN。)

    联网预训练引擎

    流程：
    1. TRIGGER  — 检测到未知概念或 active_learning_triggered → 发起联网查询
    2. FETCH    — 调用搜索引擎 / 百科 API / 视觉识别服务
    3. EXTRACT  — 从返回结果提取结构化三元组 (subject, predicate, object)
    4. INJECT   — 注入知识图谱 + 更新认知矩阵嵌入
    5. ALIGN    — 创建特征切片 + 权重快照 + 联网事件，三者时间戳对齐
    6. CONSOLIDATE — 通过后续反馈调整置信度

    三切片对齐：
        WebLearningEvent ──(feature_slice_id)──→ FeatureSlice
        WebLearningEvent ──(weight_snapshot_id)→ WeightSnapshot
        FeatureSlice     ──(weight_snapshot_id)→ WeightSnapshot
    """

    def __init__(
        self,
        web_storage: WebLearningStorage,
        slice_storage: SliceStorage,
        kg: Optional[Any] = None,
        fetch_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        extract_fn: Optional[Callable[[str, Dict[str, Any]], List[KnowledgeTriple]]] = None,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
        reason_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        reasoning_threshold: float = 0.85,
    ):
        super().__init__(name='WebLearningEngine')
        self.web_storage = web_storage
        self.slice_storage = slice_storage
        self.kg = kg
        self._fetch_fn = fetch_fn
        self._extract_fn = extract_fn
        self._embed_fn = embed_fn
        self._reason_fn = reason_fn
        # 推理置信度超过此阈值时跳过联网
        self.reasoning_threshold = reasoning_threshold

        self._concept_sources: Dict[str, List[str]] = {}
        self._concept_confidence_history: Dict[str, List[Tuple[float, float]]] = {}

    def set_fetch_function(self, fn: Callable[[str], Dict[str, Any]]):
        self._fetch_fn = fn

    def set_extract_function(self, fn: Callable[[str, Dict[str, Any]], List[KnowledgeTriple]]):
        self._extract_fn = fn

    def set_embed_function(self, fn: Callable[[str], np.ndarray]):
        self._embed_fn = fn

    def set_reason_function(self, fn: Callable[[str], Dict[str, Any]]):
        self._reason_fn = fn

    def learn(
        self,
        query_text: str,
        trigger_reason: str = "manual",
        source_type: KnowledgeSource = KnowledgeSource.SEARCH_ENGINE,
        current_weights: Optional[Dict[str, np.ndarray]] = None,
        meta_state: Any = None,
    ) -> Tuple[WebLearningEvent, Optional[FeatureSlice], Optional[str]]:
        """
        推理优先的联网学习流程:

        1. REASON   — 先用内部知识推理, 生成假设理解和预测三元组
        2. FETCH    — 联网验证 (仅当推理置信度不足时)
        3. EXTRACT  — 从联网结果提取三元组
        4. COMPARE  — 对比推理与联网结果, 计算匹配度和学习增益
        5. INJECT   — 注入修正后的知识到 KG
        6. ALIGN    — 切片对齐
        7. CONSOLIDATE — 巩固
        """
        event = WebLearningEvent(
            event_id="",
            query_text=query_text,
            query_timestamp=time.time(),
            status=WebLearningStatus.PENDING,
            trigger_reason=trigger_reason,
            source_type=source_type,
        )

        # === 阶段1: REASON — 先推理, 生成内部假设 ===
        event.status = WebLearningStatus.REASONING
        reasoning_result = self._do_reason(query_text)
        event.reasoning_hypothesis = reasoning_result.get("hypothesis", "")
        event.reasoning_confidence = reasoning_result.get("confidence", 0.0)
        event.reasoning_triples = reasoning_result.get("triples", [])
        event.reasoning_source = reasoning_result.get("source", "")

        reasoning_triples_obj = [
            KnowledgeTriple(
                subject=t["subj"], predicate=t["pred"], object=t["obj"],
                confidence=t.get("conf", 0.3),
                evidence_text=f"推理假设: {event.reasoning_hypothesis[:100]}",
            )
            for t in event.reasoning_triples
        ]

        # 推理置信度足够高 → 跳过联网, 直接注入推理结果
        if event.reasoning_confidence >= self.reasoning_threshold:
            event.skipped_web = True
            event.web_verified = False
            event.status = WebLearningStatus.REASONING_SUFFICIENT
            triples = reasoning_triples_obj
            response = {"summary": event.reasoning_hypothesis, "urls": [],
                        "length": len(event.reasoning_hypothesis),
                        "duration_ms": 0.0, "pub_time": event.query_timestamp,
                        "source": "internal_reasoning"}
        else:
            # === 阶段2: FETCH — 联网验证 ===
            event.status = WebLearningStatus.FETCHING
            response = self._do_fetch(query_text)
            if response:
                event.search_urls = response.get("urls", [])
                event.raw_response_summary = response.get("summary", "")[:500]
                event.response_length = response.get("length", 0)
                event.fetch_duration_ms = response.get("duration_ms", 0.0)

            # === 阶段3: EXTRACT — 从联网结果提取 ===
            event.status = WebLearningStatus.EXTRACTED
            web_triples = self._do_extract(query_text, response)
            pub_time = response.get("pub_time", event.query_timestamp)
            event.result_pub_time = pub_time

            for t in web_triples:
                if t.pub_time == t.learn_time:
                    t.pub_time = pub_time

            # === 阶段4: COMPARE — 对比推理与联网结果 ===
            event.status = WebLearningStatus.COMPARED
            comparison = self._do_compare(reasoning_triples_obj, web_triples)
            event.web_verified = True
            event.verification_match_score = comparison["match_score"]
            event.learning_gain = comparison["learning_gain"]

            # 融合: 以联网结果为主, 推理结果补充缺失部分
            # 联网验证匹配度高 → 提升置信度; 匹配度低 → 降低置信度
            if comparison["match_score"] > 0.6:
                # 推理与联网一致 → 置信度提升
                for t in web_triples:
                    t.confidence = min(1.0, t.confidence * 1.2)
                triples = web_triples
            else:
                # 推理与联网不一致 → 保留联网结果, 但标记学习增益
                triples = web_triples

            # 推理独有但联网未覆盖的 → 作为补充加入 (低置信度)
            web_keys = {(t.subject, t.predicate, t.object) for t in web_triples}
            for rt in reasoning_triples_obj:
                key = (rt.subject, rt.predicate, rt.object)
                if key not in web_keys:
                    rt.confidence *= 0.5  # 未验证的推理降权
                    triples.append(rt)

        # === 阶段5: INJECT — 注入知识图谱 ===
        learn_ts = event.query_timestamp
        know_times = [t.know_time for t in triples]
        if know_times:
            event.extracted_know_time_min = float(min(know_times))
            event.extracted_know_time_max = float(max(know_times))
        else:
            event.extracted_know_time_min = learn_ts
            event.extracted_know_time_max = learn_ts

        event.extracted_triples = [
            {"subj": t.subject, "pred": t.predicate, "obj": t.object,
             "conf": t.confidence, "url": t.source_url, "evidence": t.evidence_text[:200],
             "know_time": t.know_time, "pub_time": t.pub_time, "learn_time": t.learn_time}
            for t in triples
        ]
        event.triple_count = len(triples)

        concepts = set()
        for t in triples:
            concepts.add(t.subject)
            concepts.add(t.object)
        event.new_concepts = list(concepts)
        event.confidence_initial = (
            float(np.mean([t.confidence for t in triples])) if triples else 0.3
        )

        event.status = WebLearningStatus.INJECTED
        event.injection_timestamp = time.time()
        self._inject_into_kg(triples, event)
        event.affected_concepts = list(concepts)

        for concept in concepts:
            if concept not in self._concept_sources:
                self._concept_sources[concept] = []
            self._concept_sources[concept].append(event.event_id)
            if concept not in self._concept_confidence_history:
                self._concept_confidence_history[concept] = []
            self._concept_confidence_history[concept].append(
                (event.query_timestamp, event.confidence_initial)
            )

        event.status = WebLearningStatus.CONSOLIDATED
        feature_slice, weight_snap_id = self._align_slices(
            event, current_weights, meta_state
        )
        event.feature_slice_id = feature_slice.slice_id if feature_slice else None
        event.weight_snapshot_id = weight_snap_id
        event.slice_aligned = (feature_slice is not None)

        self.web_storage.save(event)
        return event, feature_slice, weight_snap_id

    def _do_reason(self, query_text: str) -> Dict[str, Any]:
        """
        推理优先: 遇到未知事物时, 先用内部知识生成假设理解

        三级推理策略:
          1. KG 类比推理 — 查询知识图谱中相似概念, 基于类比生成假设
          2. 语义分解    — 将查询分解为已知子概念, 组合理解
          3. 因果推断    — 基于已知因果关系链推断属性

        返回:
            hypothesis:  推理生成的假设理解文本
            confidence:  推理置信度 (0~1)
            triples:     预测三元组列表 [{subj, pred, obj, conf}]
            source:      推理来源
        """
        if self._reason_fn is not None:
            try:
                result = self._reason_fn(query_text)
                if result and isinstance(result, dict):
                    return result
            except Exception as e:
                self.logger.warning("推理函数执行失败: %s", e)

        # --- 默认推理: 基于知识图谱的类比推理 ---
        if self.kg is not None:
            try:
                kg_result = self.kg.query(query_text)
                if kg_result and kg_result.get("status") == "success":
                    results = kg_result.get("results", [])
                    if results:
                        best = results[0]
                        attrs = best.get("attributes", {})
                        edges = best.get("edges", [])

                        # 从 KG 结果构建假设
                        hypothesis_parts = []
                        triples = []
                        node_id = best.get("id", query_text)
                        label = attrs.get("label", node_id) if isinstance(attrs, dict) else node_id

                        hypothesis_parts.append(f"基于已有知识, {query_text} 可能与 {label} 相关")

                        # 提取属性作为预测三元组
                        if isinstance(attrs, dict):
                            for k, v in list(attrs.items())[:5]:
                                if k in ("label", "type", "source", "added_at"):
                                    continue
                                val_str = str(v)[:50] if not isinstance(v, dict) else str(v.get("value", ""))[:50]
                                if val_str.strip():
                                    triples.append({
                                        "subj": query_text,
                                        "pred": k,
                                        "obj": val_str,
                                        "conf": 0.4,
                                    })
                                    hypothesis_parts.append(f"它可能具有{k}={val_str}")

                        # 从边关系生成预测
                        for edge in edges[:5]:
                            target = edge.get("target", "")
                            rel = edge.get("relation", edge.get("label", "related_to"))
                            if target:
                                triples.append({
                                    "subj": query_text,
                                    "pred": rel,
                                    "obj": target,
                                    "conf": 0.35,
                                })

                        # 置信度: 基于匹配类型
                        match_type = best.get("match_type", "fuzzy")
                        confidence = 0.7 if match_type == "exact_node" else 0.4

                        return {
                            "hypothesis": "。".join(hypothesis_parts[:5]),
                            "confidence": confidence,
                            "triples": triples[:10],
                            "source": "kg_analogy",
                        }
            except Exception as e:
                self.logger.debug("KG 推理失败: %s", e)

        # --- 语义分解推理: 将查询拆分为子词, 基于已知子词组合理解 ---
        words = [w for w in query_text.lower().split() if len(w) > 1]
        if not words:
            words = [query_text]

        triples = []
        for w in words[:5]:
            triples.append({
                "subj": query_text,
                "pred": "related_to",
                "obj": w,
                "conf": 0.2,
            })

        return {
            "hypothesis": f"我对 '{query_text}' 的初步理解: 可能与 {', '.join(words[:3])} 相关, 需要联网验证",
            "confidence": 0.15,
            "triples": triples,
            "source": "semantic_decomposition",
        }

    def _do_compare(
        self,
        reasoning_triples: List[KnowledgeTriple],
        web_triples: List[KnowledgeTriple],
    ) -> Dict[str, Any]:
        """
        对比推理结果与联网结果, 计算匹配度和学习增益

        匹配度: 推理三元组与联网三元组的重叠比例
        学习增益: 联网独有信息量 (推理未覆盖的新知识比例)
        """
        if not reasoning_triples and not web_triples:
            return {"match_score": 0.0, "learning_gain": 0.0}

        if not reasoning_triples:
            return {"match_score": 0.0, "learning_gain": 1.0}

        if not web_triples:
            return {"match_score": 0.0, "learning_gain": 0.0}

        # 计算 (subject, predicate) 匹配 — 同一主体的同一属性
        reasoning_keys = {(t.subject.lower(), t.predicate.lower()) for t in reasoning_triples}
        web_keys = {(t.subject.lower(), t.predicate.lower()) for t in web_triples}

        # 完全匹配 (subject, predicate, object 都一致)
        reasoning_full = {(t.subject.lower(), t.predicate.lower(), t.object.lower()) for t in reasoning_triples}
        web_full = {(t.subject.lower(), t.predicate.lower(), t.object.lower()) for t in web_triples}

        exact_matches = reasoning_full & web_full
        partial_matches = reasoning_keys & web_keys

        # 匹配度: 部分匹配占推理总数的比例 + 完全匹配的额外加权
        match_score = len(partial_matches) / max(1, len(reasoning_keys))
        if exact_matches:
            match_score = min(1.0, match_score + len(exact_matches) * 0.1)

        # 学习增益: 联网独有的新信息比例
        web_only = web_keys - reasoning_keys
        learning_gain = len(web_only) / max(1, len(web_keys))

        return {
            "match_score": float(match_score),
            "learning_gain": float(learning_gain),
            "exact_matches": len(exact_matches),
            "partial_matches": len(partial_matches),
            "web_only_new": len(web_only),
        }

    def _do_fetch(self, query_text: str) -> Dict[str, Any]:
        """
        通过全局网关联网 (自动享受缓存分类 + 语义去重 + 限流)

        流程:
          1. 先查网关缓存 (命中则零流量)
          2. 未命中则调用注入的 fetch_fn 或 RealWebFetcher
          3. 结果自动被网关缓存和分类
        """
        # 优先通过全局网关 (享受缓存分类 + 语义去重)
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.gateway import WebFetchGateway
            gateway = WebFetchGateway.get_instance()
            # 如果后端未设置, 注入我们的 fetch_fn
            if gateway._fetch_backend is None and self._fetch_fn is not None:
                gateway.set_fetch_backend(self._fetch_fn)
            result = gateway.fetch(query_text)
            if result.get("summary"):
                return result
        except Exception as e:
            self.logger.debug("网关查询异常, 降级直连: %s", e)

        # 降级: 直接调用注入的 fetch_fn
        if self._fetch_fn is not None:
            try:
                return self._fetch_fn(query_text)
            except Exception as e:
                self.logger.warning("联网查询失败: %s", e)
        return {
            "urls": [],
            "summary": f"模拟查询: {query_text}（未配置真实搜索引擎）",
            "length": len(query_text),
            "duration_ms": 1.0,
            "pub_time": time.time(),
        }

    def _do_extract(
        self, query_text: str, response: Dict[str, Any]
    ) -> List[KnowledgeTriple]:
        if self._extract_fn is not None:
            try:
                return self._extract_fn(query_text, response)
            except Exception as e:
                self.logger.warning("三元组提取失败: %s", e)

        summary = response.get("summary", "")
        words = set(query_text.lower().split()) | set(summary.lower().split())
        triples = []
        for w in list(words)[:5]:
            if len(w) > 1:
                triples.append(KnowledgeTriple(
                    subject=w,
                    predicate="related_to",
                    object=query_text.split()[0] if query_text.split() else w,
                    confidence=0.3,
                    source_url=response.get("urls", [""])[0] if response.get("urls") else "",
                    evidence_text=summary[:200],
                ))
        return triples

    def _inject_into_kg(
        self, triples: List[KnowledgeTriple], event: WebLearningEvent
    ):
        if self.kg is None:
            return

        nodes_added = 0
        edges_added = 0
        nodes_modified = 0

        for t in triples:
            if hasattr(self.kg, 'get_node'):
                node = self.kg.get_node(t.subject)
                if not node:
                    if hasattr(self.kg, 'add_entity'):
                        self.kg.add_entity(t.subject, {
                            "source": event.event_id,
                            "confidence": t.confidence,
                            "added_at": time.time(),
                        })
                        nodes_added += 1
                else:
                    nodes_modified += 1

                node = self.kg.get_node(t.object)
                if not node:
                    if hasattr(self.kg, 'add_entity'):
                        self.kg.add_entity(t.object, {
                            "source": event.event_id,
                            "confidence": t.confidence * 0.8,
                            "added_at": time.time(),
                        })
                        nodes_added += 1

            if hasattr(self.kg, 'add_relation'):
                try:
                    self.kg.add_relation(t.subject, t.predicate, t.object)
                    edges_added += 1
                except Exception:
                    import traceback; import logging
                    get_logger("web_learning_engine").debug('skip: %s', traceback.format_exc()[-120:])
        event.kg_nodes_added = nodes_added
        event.kg_edges_added = edges_added
        event.kg_nodes_modified = nodes_modified

    def _align_slices(
        self,
        event: WebLearningEvent,
        current_weights: Optional[Dict[str, np.ndarray]] = None,
        meta_state: Any = None,
    ) -> Tuple[Optional[FeatureSlice], Optional[str]]:
        now = time.time()

        feature_integral = None
        integ_norm = 0.0
        if meta_state is not None:
            integ_s = getattr(meta_state, "integral_state", None)
            if integ_s is not None:
                feature_integral = getattr(integ_s, "z_integ", None)
                if feature_integral is not None:
                    feature_integral = np.asarray(feature_integral, dtype=np.float32).copy()
                    integ_norm = float(np.linalg.norm(feature_integral))

        slc = FeatureSlice(
            slice_id=f"slice_web_{int(now * 1000)}_{uuid.uuid4().hex[:8]}",
            slice_type=SliceType.WEB_LEARNING,
            start_time=event.query_timestamp,
            end_time=event.injection_timestamp,
            feature_integral=feature_integral,
            integ_norm=integ_norm,
            energy_profile=0.5,
            gradient_norm=0.0,
            gradient_phase="unknown",
            learning_rate=0.01,
            maturity_score=0.0,
            key_concepts=event.new_concepts,
            min_know_time=event.extracted_know_time_min,
            max_know_time=event.extracted_know_time_max,
            min_pub_time=event.result_pub_time,
            max_pub_time=event.result_pub_time,
            label=f"联网学习: {event.query_text[:40]}",
            tags=["web_learning", event.source_type.value] + event.new_concepts,
            metadata={
                "web_event_id": event.event_id,
                "trigger_reason": event.trigger_reason,
                "triple_count": event.triple_count,
            },
        )
        self.slice_storage.save(slc)

        weight_snap_id = None
        if current_weights is not None and len(current_weights) > 0:
            weight_snap_id = f"wsnap_web_{int(now * 1000)}_{uuid.uuid4().hex[:8]}"
            slc.weight_snapshot_id = weight_snap_id
            self.slice_storage.save(slc)

        return slc, weight_snap_id

    def correct_knowledge(
        self,
        event_id: str,
        correction: Dict[str, Any],
        new_confidence: float,
    ) -> bool:
        event = self.web_storage.load(event_id)
        if event is None:
            return False

        event.correction_history.append({
            "timestamp": time.time(),
            "correction": correction,
            "old_confidence": event.confidence_current,
            "new_confidence": new_confidence,
        })
        event.confidence_current = new_confidence

        if new_confidence < 0.1:
            event.status = WebLearningStatus.REJECTED
        elif new_confidence > 0.7:
            event.status = WebLearningStatus.CONSOLIDATED
        else:
            event.status = WebLearningStatus.CORRECTED

        self.web_storage.save(event)

        if correction.get("concept"):
            concept = correction["concept"]
            if concept in self._concept_confidence_history:
                self._concept_confidence_history[concept].append(
                    (time.time(), new_confidence)
                )

        return True

    def trace_concept(self, concept_name: str) -> Dict[str, Any]:
        events = self._concept_sources.get(concept_name, [])
        confidence_history = self._concept_confidence_history.get(concept_name, [])

        if not events:
            return {
                "concept": concept_name,
                "found": False,
                "source_events": 0,
                "source_event_ids": [],
                "confidence_history": [],
                "recent_source_details": [],
            }

        event_details = []
        for eid in events[-20:]:
            evt = self.web_storage.load(eid)
            if evt:
                event_details.append({
                    "event_id": eid,
                    "timestamp": evt.query_timestamp,
                    "query": evt.query_text[:80],
                    "status": evt.status.value,
                    "confidence": evt.confidence_current,
                    "source_urls": evt.search_urls[:3],
                    "triples": evt.extracted_triples[:5],
                })

        return {
            "concept": concept_name,
            "source_events": len(events),
            "source_event_ids": events,
            "confidence_history": [
                {"time": ts, "confidence": cf}
                for ts, cf in confidence_history
            ],
            "recent_source_details": event_details,
        }

    def get_triple_aligned_slices(
        self, event_id: str
    ) -> Dict[str, Any]:
        event = self.web_storage.load(event_id)
        if event is None:
            return {"error": f"事件 {event_id} 不存在"}

        result = {"web_event": event.to_serializable()}

        if event.feature_slice_id:
            slc = self.slice_storage.load(event.feature_slice_id)
            if slc:
                result["feature_slice"] = {
                    "slice_id": slc.slice_id,
                    "time_span": (slc.start_time, slc.end_time),
                    "integ_norm": slc.integ_norm,
                    "concepts": slc.key_concepts,
                    "weight_snapshot_id": slc.weight_snapshot_id,
                }

        return result

    def replay_event(self, event_id: str) -> Dict[str, Any]:
        event = self.web_storage.load(event_id)
        if event is None:
            return {"error": f"事件 {event_id} 不存在"}

        return {
            "event_id": event_id,
            "query": event.query_text,
            "timestamp": event.query_timestamp,
            "status": event.status.value,
            "triples_injected": event.extracted_triples,
            "concepts_learned": event.new_concepts,
            "kg_changes": {
                "nodes_added": event.kg_nodes_added,
                "edges_added": event.kg_edges_added,
                "nodes_modified": event.kg_nodes_modified,
            },
            "aligned_feature_slice": event.feature_slice_id,
            "aligned_weight_snapshot": event.weight_snapshot_id,
            "confidence_trajectory": {
                "initial": event.confidence_initial,
                "current": event.confidence_current,
                "corrections": len(event.correction_history),
            },
        }

    def get_statistics(self) -> Dict[str, Any]:
        stats = self.web_storage.get_statistics()
        stats["concepts_tracked"] = len(self._concept_sources)
        return stats


__all__ = [
    "WebLearningEngine",
]
