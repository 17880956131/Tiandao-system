# -*- coding: utf-8 -*-
"""
环境好奇心学习器 — 推理优先 + 联网查询 + 虚拟屏 Mixin

从 EnvironmentalCuriosityLearner 主类中提取的 Track 2 方法组:
  - 联网查询 + 虚拟屏呈现 + 概念学习
  - 推理优先机制 (内部推理 → 置信度评估 → 跳过/确认联网)
  - 推理-联网对比验证
  - 训练信号生成
"""


from __future__ import annotations

import time
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# 从主模块延迟导入 dataclasses，避免循环导入
# 在模块加载时主模块的 dataclasses 已经定义完成

_logger = logging.getLogger("EnvCuriosityLearner.Reasoning")


class EnvironmentLearnerReasoningMixin:
    """
    推理优先 + 联网查询 + 虚拟屏学习 Mixin

    提供方法:
      - _query_and_learn_virtual_screen: 推理优先的联网查询 + 虚拟屏 + 学习
      - _internal_reason: 三级内部推理 (KG类比 → 第一人称 → 语义分解)
      - _learn_from_reasoning: 从推理结果直接学习
      - _compare_reasoning_with_web: 对比推理与联网结果
      - _present_on_virtual_screen: 虚拟屏呈现
      - _generate_query_keywords / _extract_concept_name / _extract_attributes: 工具方法
      - get_training_signal: 训练信号生成
    """

    # ── 轨2: 联网查询 + 虚拟屏查看 + 学习注入 ────────────────

    def _query_and_learn_virtual_screen(self, entity,
                                        visual_sig: np.ndarray,
                                        env_concepts: Dict[str, float],
                                        trigger_type: str = "novelty"
                                        ) -> Optional[Dict[str, Any]]:
        """
        推理优先的联网查询 + 虚拟屏查看 + 学习注入 + KG更新

        完整流程:
          1. 生成查询关键词
          2. ★先推理★ — 用内部知识生成假设理解
          3. 评估推理置信度 → 高则跳过联网, 低则联网验证
          4. 发起联网搜索 (仅当推理不足时)
          5. ★对比★ — 对比推理与联网结果, 学习差异
          6. 结果呈现在虚拟屏上（模型"看到"搜索结果）
          7. 模型"阅读"虚拟屏内容，提取知识
          8. 概念学习 → Hilbert注入
          9. 更新知识图谱（闭环）
        """
        # 延迟导入 dataclasses (模块级别已定义)
        from .environment_learner import LearnedConcept

        if trigger_type == "active_exploration":
            query_text = self._exploration_topics[self._explore_topic_idx % len(self._exploration_topics)]
            self._explore_topic_idx += 1
            query_keywords = [query_text]
        else:
            query_keywords = self._generate_query_keywords(visual_sig, env_concepts)
            query_text = " ".join(query_keywords)

        if not query_text or len(query_text) < 2:
            return None

        self._last_query_time[entity.entity_id] = time.time()
        entity.query_count += 1

        # === ★阶段1: 先推理 — 用内部知识生成假设理解 ===
        reasoning_result = self._internal_reason(query_text, entity, env_concepts)
        reasoning_hypothesis = reasoning_result.get("hypothesis", "")
        reasoning_confidence = reasoning_result.get("confidence", 0.0)
        reasoning_triples = reasoning_result.get("triples", [])
        reasoning_source = reasoning_result.get("source", "unknown")

        _logger.info(
            "推理优先: query='%s' | 置信度=%.2f | 来源=%s | 假设='%s...' | 三元组数=%d",
            query_text, reasoning_confidence, reasoning_source,
            reasoning_hypothesis[:50], len(reasoning_triples)
        )

        # === 评估: 推理置信度足够高 → 跳过联网 ===
        if reasoning_confidence >= 0.85:
            _logger.info("推理置信度 %.2f >= 0.85, 跳过联网查询", reasoning_confidence)
            # 直接用推理结果学习
            learned_concept = self._learn_from_reasoning(
                query_text, reasoning_result, entity
            )
            return {
                "query": query_text,
                "learned": learned_concept is not None,
                "kg_updated": learned_concept is not None,
                "skipped_web": True,
                "reasoning_confidence": reasoning_confidence,
                "reasoning_source": reasoning_source,
                "hypothesis": reasoning_hypothesis,
            }

        # === ★阶段2: 联网验证 (推理置信度不足时) ===
        if self._web_fetcher is None:
            # 没有联网能力, 用推理结果降级处理
            _logger.debug("无联网能力, 使用推理结果降级学习")
            learned_concept = self._learn_from_reasoning(
                query_text, reasoning_result, entity, confidence_scale=0.6
            )
            return {
                "query": query_text,
                "learned": learned_concept is not None,
                "kg_updated": learned_concept is not None,
                "skipped_web": True,
                "reasoning_confidence": reasoning_confidence,
                "reasoning_source": reasoning_source,
                "hypothesis": reasoning_hypothesis,
            }

        try:
            # 通过全局网关联网 (享受缓存分类 + 语义去重)
            try:
                from common.L3_0_base.models_cognitive.web_fetcher.gateway import WebFetchGateway
                gateway = WebFetchGateway.get_instance()
                if gateway._fetch_backend is None and self._web_fetcher is not None:
                    gateway.set_fetch_backend(self._web_fetcher.fetch)
                search_result = gateway.fetch(query_text)
            except Exception as e:
                _logger.warning("_query_and_learn_virtual_screen 执行失败: %s", e)
                search_result = self._web_fetcher.fetch(query_text) if self._web_fetcher else {}
        except Exception as e:
            _logger.debug("联网查询失败: %s, 使用推理结果降级", e)
            learned_concept = self._learn_from_reasoning(
                query_text, reasoning_result, entity, confidence_scale=0.5
            )
            return {
                "query": query_text,
                "learned": learned_concept is not None,
                "kg_updated": learned_concept is not None,
                "web_error": str(e),
                "reasoning_confidence": reasoning_confidence,
            }

        # === 虚拟屏呈现: 搜索结果展示在虚拟屏上 ===
        screen_page = self._present_on_virtual_screen(query_text, search_result)
        entity.kg_checked = True

        summary = search_result.get("summary", "")
        source = search_result.get("source", "none")

        if not summary or source == "none":
            # 联网无结果, 使用推理结果降级
            learned_concept = self._learn_from_reasoning(
                query_text, reasoning_result, entity, confidence_scale=0.5
            )
            return {
                "query": query_text, "learned": learned_concept is not None,
                "kg_updated": learned_concept is not None,
                "reasoning_confidence": reasoning_confidence,
                "web_verified": False,
            }

        concept_name = self._extract_concept_name(summary, query_keywords)
        if not concept_name:
            concept_name = query_keywords[0] if query_keywords else query_text

        attributes = self._extract_attributes(summary, concept_name)

        # === ★阶段3: 对比推理与联网结果 ===
        comparison = self._compare_reasoning_with_web(
            reasoning_triples, attributes, concept_name
        )
        match_score = comparison["match_score"]
        learning_gain = comparison["learning_gain"]

        _logger.info(
            "推理验证: query='%s' | 匹配度=%.2f | 学习增益=%.2f | 推理独有=%d | 联网独有=%d",
            query_text, match_score, learning_gain,
            comparison.get("reasoning_only", 0), comparison.get("web_only", 0)
        )

        # 匹配度高 → 提升概念学习置信度 (推理被验证)
        # 匹配度低 → 联网结果优先, 但记录差异供后续学习
        if match_score > 0.6:
            # 推理被验证 → 提升属性置信度
            attributes = [(n, v, min(1.0, c * 1.3)) for n, v, c in attributes]

        # === 概念学习: 模型"阅读"虚拟屏后理解知识 ===
        if self._concept_projector is not None:
            try:
                for attr_name, attr_value, conf in attributes[:5]:
                    self._concept_projector.learn_attribute(
                        concept_name, attr_name, attr_value, conf
                    )
            except Exception as e:
                _logger.debug("概念属性学习失败: %s", e)

        if self._hilbert is not None:
            try:
                if hasattr(self._hilbert, 'register_concept'):
                    prior_w = max(0.3, entity.confidence * 0.8)
                    self._hilbert.register_concept(
                        concept_name, prior_weight=prior_w
                    )
            except Exception as e:
                _logger.debug("Hilbert概念注册失败: %s", e)

        # === 知识图谱更新: 形成本地知识积累闭环 ===
        kg_updated = False
        if self.kg_update_enabled and self._kg_integrator.is_available():
            try:
                kg_updated = self._kg_integrator.update_from_learned(
                    concept_name, attributes, source=source
                )
                if kg_updated:
                    self._kg_integrator.add_relation(
                        "环境学习", "发现了", concept_name
                    )
            except Exception as e:
                _logger.debug("KG更新失败: %s", e)

        learned = LearnedConcept(
            name=concept_name,
            attributes=attributes,
            learned_at=time.time(),
            source=source,
            hilbert_registered=True,
            kg_updated=kg_updated,
        )
        self._learned_concepts[concept_name] = learned
        entity.learned = True
        entity.name_guess = concept_name

        _logger.info(
            "学习新概念: %s (%d个属性, 来源=%s, KG更新=%s, 推理匹配=%.2f, 学习增益=%.2f)",
            concept_name, len(attributes), source,
            "是" if kg_updated else "否",
            match_score, learning_gain
        )

        return {
            "query": query_text,
            "concept": concept_name,
            "attributes": len(attributes),
            "source": source,
            "learned": True,
            "kg_updated": kg_updated,
            "virtual_screen_viewed": screen_page.viewed,
            # 推理优先机制新增字段
            "reasoning_confidence": reasoning_confidence,
            "reasoning_source": reasoning_source,
            "reasoning_hypothesis": reasoning_hypothesis,
            "web_verified": True,
            "verification_match_score": match_score,
            "learning_gain": learning_gain,
        }

    # ── 推理优先: 内部推理 + 对比验证 ───────────────────────

    def _internal_reason(self, query_text: str, entity,
                         env_concepts: Dict[str, float]) -> Dict[str, Any]:
        """
        内部推理: 遇到未知事物时, 先用已有知识生成假设理解

        三级推理策略:
          1. KG 类比 — 查询知识图谱中相似概念
          2. 第一人称提示 — 用 FirstPersonHinter 生成已知判断
          3. 语义分解 — 将查询分解为子词组合理解

        返回:
            hypothesis:  假设理解文本
            confidence:  推理置信度 (0~1)
            triples:     预测三元组
            source:      推理来源
        """
        # --- 策略1: KG 类比推理 ---
        if self._kg is not None:
            try:
                kg_result = self._kg.query(query_text)
                if kg_result and kg_result.get("status") == "success":
                    results = kg_result.get("results", [])
                    if results:
                        best = results[0]
                        attrs = best.get("attributes", {})
                        edges = best.get("edges", [])
                        match_type = best.get("match_type", "fuzzy")
                        node_id = best.get("id", query_text)
                        label = attrs.get("label", node_id) if isinstance(attrs, dict) else node_id

                        hypothesis_parts = [f"基于已有知识, {query_text} 可能与 {label} 相关"]
                        triples = []

                        if isinstance(attrs, dict):
                            for k, v in list(attrs.items())[:5]:
                                if k in ("label", "type", "source", "added_at", "confidence"):
                                    continue
                                val_str = str(v)[:50] if not isinstance(v, dict) else str(v.get("value", ""))[:50]
                                if val_str.strip():
                                    triples.append({
                                        "subj": query_text, "pred": k, "obj": val_str, "conf": 0.4,
                                    })
                                    hypothesis_parts.append(f"可能具有{k}={val_str}")

                        for edge in edges[:5]:
                            target = edge.get("target", "")
                            rel = edge.get("relation", edge.get("label", "related_to"))
                            if target:
                                triples.append({
                                    "subj": query_text, "pred": rel, "obj": target, "conf": 0.35,
                                })

                        confidence = 0.75 if match_type == "exact_node" else 0.45
                        return {
                            "hypothesis": "。".join(hypothesis_parts[:5]),
                            "confidence": confidence,
                            "triples": triples[:10],
                            "source": "kg_analogy",
                        }
            except Exception as e:
                _logger.debug("KG 推理失败: %s", e)

        # --- 策略2: 第一人称提示 ---
        hint = self._hinter.generate_hint(query_text, entity.confidence)
        if hint:
            return {
                "hypothesis": hint,
                "confidence": 0.3,
                "triples": [{"subj": query_text, "pred": "described_as", "obj": hint[:50], "conf": 0.25}],
                "source": "first_person_hint",
            }

        # --- 策略3: 语义分解 ---
        words = [w for w in query_text.lower().split() if len(w) > 1]
        if not words:
            words = [query_text]
        triples = [{"subj": query_text, "pred": "related_to", "obj": w, "conf": 0.15} for w in words[:5]]
        return {
            "hypothesis": f"我对 '{query_text}' 的初步理解: 可能与 {', '.join(words[:3])} 相关, 需要联网验证",
            "confidence": 0.1,
            "triples": triples,
            "source": "semantic_decomposition",
        }

    def _learn_from_reasoning(self, query_text: str, reasoning_result: Dict,
                              entity,
                              confidence_scale: float = 1.0) -> Optional[Any]:
        """从推理结果直接学习 (推理置信度足够高时跳过联网)"""
        from .environment_learner import LearnedConcept

        triples = reasoning_result.get("triples", [])
        if not triples:
            return None

        concept_name = query_text.split()[0] if query_text.split() else query_text
        attributes = []
        for t in triples[:5]:
            pred = t.get("pred", "related_to")
            obj = t.get("obj", "")
            conf = t.get("conf", 0.3) * confidence_scale
            if obj:
                attributes.append((pred, obj, conf))

        if not attributes:
            return None

        # 概念学习
        if self._concept_projector is not None:
            try:
                for attr_name, attr_value, conf in attributes[:5]:
                    self._concept_projector.learn_attribute(
                        concept_name, attr_name, attr_value, conf
                    )
            except Exception as e:
                _logger.debug("概念属性学习失败: %s", e)

        # Hilbert 注册
        if self._hilbert is not None:
            try:
                if hasattr(self._hilbert, 'register_concept'):
                    prior_w = max(0.3, reasoning_result.get("confidence", 0.3) * 0.8)
                    self._hilbert.register_concept(concept_name, prior_weight=prior_w)
            except Exception as e:
                _logger.debug("Hilbert概念注册失败: %s", e)

        # KG 更新
        kg_updated = False
        if self.kg_update_enabled and self._kg_integrator.is_available():
            try:
                kg_updated = self._kg_integrator.update_from_learned(
                    concept_name, attributes, source="internal_reasoning"
                )
            except Exception as e:
                _logger.debug("KG更新失败: %s", e)

        learned = LearnedConcept(
            name=concept_name,
            attributes=attributes,
            learned_at=time.time(),
            source="internal_reasoning",
            hilbert_registered=True,
            kg_updated=kg_updated,
        )
        self._learned_concepts[concept_name] = learned
        entity.learned = True
        entity.name_guess = concept_name

        _logger.info(
            "推理学习(跳过联网): %s (%d属性, 置信度=%.2f, KG更新=%s)",
            concept_name, len(attributes),
            reasoning_result.get("confidence", 0.0),
            "是" if kg_updated else "否"
        )
        return learned

    def _compare_reasoning_with_web(
        self,
        reasoning_triples: List[Dict[str, Any]],
        web_attributes: List[Tuple[str, str, float]],
        concept_name: str,
    ) -> Dict[str, Any]:
        """
        对比推理结果与联网结果

        匹配度: 推理预测的属性在联网结果中出现的比例
        学习增益: 联网独有属性的比例 (推理未预测到的新知识)
        """
        if not reasoning_triples and not web_attributes:
            return {"match_score": 0.0, "learning_gain": 0.0}

        if not reasoning_triples:
            return {"match_score": 0.0, "learning_gain": 1.0,
                    "reasoning_only": 0, "web_only": len(web_attributes)}

        if not web_attributes:
            return {"match_score": 0.0, "learning_gain": 0.0,
                    "reasoning_only": len(reasoning_triples), "web_only": 0}

        # 推理预测的属性键集合
        reasoning_preds = {t.get("pred", "").lower() for t in reasoning_triples}
        reasoning_objs = {t.get("obj", "").lower() for t in reasoning_triples}

        # 联网提取的属性键集合
        web_preds = {attr[0].lower() for attr in web_attributes}
        web_objs = {attr[1].lower() for attr in web_attributes}

        # 属性名匹配
        pred_matches = reasoning_preds & web_preds
        # 属性值匹配
        obj_matches = reasoning_objs & web_objs

        # 匹配度
        match_score = len(pred_matches) / max(1, len(reasoning_preds))
        if obj_matches:
            match_score = min(1.0, match_score + len(obj_matches) * 0.1)

        # 学习增益: 联网独有属性
        web_only = web_preds - reasoning_preds
        learning_gain = len(web_only) / max(1, len(web_preds))

        # 推理独有属性 (未被联网验证)
        reasoning_only = reasoning_preds - web_preds

        return {
            "match_score": float(match_score),
            "learning_gain": float(learning_gain),
            "reasoning_only": len(reasoning_only),
            "web_only": len(web_only),
            "pred_matches": len(pred_matches),
            "obj_matches": len(obj_matches),
        }

    def _present_on_virtual_screen(self, query: str,
                                   search_result: Dict) -> Any:
        """
        将搜索结果呈现在虚拟屏上

        隐喻: 模型面前有一块虚拟屏幕，搜索结果就显示在上面
        模型可以"看到"并"阅读"这些内容

        这是一个象征性的呈现层，记录搜索历史和查看状态
        """
        from .environment_learner import VirtualScreenPage

        now = time.time()
        page = VirtualScreenPage(
            query=query,
            title=search_result.get("title", query),
            summary=search_result.get("summary", ""),
            urls=search_result.get("urls", []),
            snippets=search_result.get("snippets", []),
            source=search_result.get("source", "none"),
            viewed=True,
            view_duration=0.5,
            timestamp=now,
        )

        self._virtual_screen_history.append(page)
        if len(self._virtual_screen_history) > self._max_screen_history:
            self._virtual_screen_history.pop(0)

        _logger.debug(
            "虚拟屏呈现: [%s] %s (来源=%s)",
            query[:20], page.title[:30] if page.title else "无标题",
            page.source
        )

        return page

    # ── 查询关键词生成 ────────────────────────────────────────

    def _generate_query_keywords(self, visual_sig: np.ndarray,
                                 env_concepts: Dict[str, float]) -> List[str]:
        """从视觉特征和环境概念推断查询关键词"""
        keywords = []

        if len(visual_sig) >= 3:
            r, g, b = visual_sig[0], visual_sig[1], visual_sig[2]
            if r > 0.6 and g < 0.4 and b < 0.4:
                keywords.append("红色物体")
            elif r < 0.4 and g > 0.6 and b < 0.4:
                keywords.append("绿色物体")
            elif r < 0.4 and g < 0.4 and b > 0.6:
                keywords.append("蓝色物体")
            elif r > 0.5 and g > 0.5 and b < 0.4:
                keywords.append("黄色物体")

        for concept, weight in sorted(env_concepts.items(), key=lambda x: -x[1])[:5]:
            if weight > 0.3 and concept not in ("运动", "静止", "变化", "新", "好奇", "探索", "注意", "感知", "视觉", "声音", "响", "静"):
                keywords.append(concept)

        if not keywords:
            keywords.append("未知物体")
            if visual_sig[7] > 0.4:
                keywords.append("高对比度")

        return keywords[:3]

    # ── 概念名与属性提取 ──────────────────────────────────────

    def _extract_concept_name(self, summary: str,
                              keywords: List[str]) -> str:
        """从搜索摘要中提取最可能的概念名称"""
        if not summary:
            return ""

        lines = [l.strip() for l in summary.split("\n") if l.strip()]
        if lines:
            first = lines[0]
            if len(first) < 30:
                return first
            words = first.split()
            if words:
                return words[0][:20]

        if keywords:
            return keywords[0]

        return ""

    def _extract_attributes(self, summary: str,
                            concept_name: str) -> List[Tuple[str, str, float]]:
        """从搜索摘要中提取概念属性"""
        attributes = []

        if not summary:
            return attributes

        if len(summary) > 50:
            desc = summary[:200]
            attributes.append(("描述", desc, 0.6))

        lines = [l.strip() for l in summary.split("\n") if l.strip()]
        for line in lines[:5]:
            if "是" in line and len(line) < 50:
                parts = line.split("是", 1)
                if len(parts) == 2 and parts[1].strip():
                    attributes.append(("定义", parts[1].strip()[:50], 0.5))
                    break

        if len(attributes) < 2:
            attributes.append(("来源", "网络搜索", 0.3))

        return attributes

    # ── 训练信号生成 ──────────────────────────────────────────

    def get_training_signal(self) -> Optional[Dict[str, Any]]:
        """
        生成训练增强信号 — 供全脑训练循环使用

        返回包含新概念学习的额外损失/目标，None 表示无新知识
        """
        if not self._learned_concepts:
            return None

        recent = [
            name for name, lc in self._learned_concepts.items()
            if time.time() - lc.learned_at < 60.0
        ]
        if not recent:
            return None

        first_person_hints = []
        for name in recent[:3]:
            hint = self._hinter.generate_hint(name, 0.8)
            if hint:
                first_person_hints.append(hint)

        return {
            "new_concepts": recent,
            "concept_count": len(recent),
            "novelty_bonus": 0.1 * len(recent),
            "first_person_hints": first_person_hints,
        }
