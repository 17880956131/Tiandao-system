# -*- coding: utf-8 -*-
"""KGActiveExplorer — Agent驱动的知识图谱主动探索引擎

核心思路:
  AgREE (Agentic Reasoning for Knowledge Graph Completion on Emerging Entities):
    将新概念的理解过程建模为一系列搜索行动——根据当前已获取的信息，
    自主判断下一步需要什么信息，执行检索操作（搜索网页/查阅文档），
    逐步构建完整、准确的 (主体, 关系, 客体) 三元组。

适用场景:
  - 处理快速变化的信息场景（如每日新闻中抽取新兴实体）
  - 发现已知实体间未知的关系（链接预测补全）
  - 用户引入新概念时自动构建知识图谱

集成:
  KGLearner.fetch_missing_facts() → KGActiveExplorer.explore()
  → 返回 CandidateFact 列表 → KGLearner 写入 KG

用法:
  explorer = KGActiveExplorer()
  facts = explorer.explore("量子纠缠", depth=2)
  # → [CandidateFact("量子纠缠", "是", "物理现象", source="web", confidence=0.85), ...]
"""


from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L1_0_definitions.types.knowledge.graph.candidate_fact import CandidateFact


logger = logging.getLogger("KGActiveExplorer")


# ═══════════════════════════════════════════════════════════════
# 数据模型
# ═══════════════════════════════════════════════════════════════

from common.L1_0_definitions.types.knowledge_graph.explorer_types import (
    SearchAction,
    KGSearchResult as SearchResult,
)


@dataclass
class ExplorationTrace:
    entity: str
    depth: int
    actions: List[SearchAction] = field(default_factory=list)
    results: List[KGSearchResult] = field(default_factory=list)
    triples_discovered: int = 0
    started_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "entity": self.entity, "depth": self.depth,
            "actions_count": len(self.actions),
            "results_count": len(self.results),
            "triples": self.triples_discovered,
            "elapsed_ms": round((time.time() - self.started_at) * 1000),
        }


# ═══════════════════════════════════════════════════════════════
# 实体词典 — 构建在内存中的轻量级知识库
# ═══════════════════════════════════════════════════════════════

_ENTITY_DICTIONARY: Dict[str, Dict[str, Any]] = {
    "苹果": {
        "type": ["水果", "公司"],
        "is_a": ["水果", "蔷薇科"],
        "has_attribute": ["红色", "酸甜", "圆形", "维生素C"],
        "located_in": ["果园", "温带地区"],
        "related_to": ["牛顿", "iPhone", "健康"],
    },
    "香蕉": {
        "type": ["水果"],
        "is_a": ["水果", "芭蕉科"],
        "has_attribute": ["黄色", "甜", "长条形", "钾"],
        "located_in": ["热带地区"],
        "related_to": ["运动", "早餐"],
    },
    "猫": {
        "type": ["动物"],
        "is_a": ["哺乳动物", "猫科"],
        "has_attribute": ["毛茸茸", "敏捷", "夜行"],
        "part_of": ["宠物"],
        "related_to": ["老鼠", "古埃及", "互联网"],
    },
    "量子纠缠": {
        "type": ["物理概念"],
        "is_a": ["量子力学现象", "量子信息基础"],
        "has_attribute": ["非局域性", "瞬时关联", "不可克隆"],
        "related_to": ["量子计算", "量子通信", "EPR佯谬", "贝尔不等式"],
        "used_for": ["量子密钥分发", "量子隐形传态"],
    },
    "深度学习": {
        "type": ["技术"],
        "is_a": ["机器学习", "人工智能"],
        "has_attribute": ["多层神经网络", "端到端学习", "需要大量数据"],
        "related_to": ["反向传播", "GPU", "Transformer"],
        "used_for": ["图像识别", "自然语言处理", "自动驾驶"],
    },
    "天道系统": {
        "type": ["软件系统"],
        "is_a": ["认知代理系统", "人工智能架构"],
        "has_attribute": ["九层一体架构", "三线验证", "持续学习", "配置驱动"],
        "related_to": ["知识图谱", "认知矩阵", "世界模型"],
        "used_for": ["感知", "认知", "执行", "学习"],
    },
}


# ═══════════════════════════════════════════════════════════════
# 三元组抽取器 (规则 + 词典)
# ═══════════════════════════════════════════════════════════════

class TripleExtractor:
    EXTRACT_PATTERNS = [
        (re.compile(r'([\u4e00-\u9fa5]{2,8})是(一种|一个|指)?([\u4e00-\u9fa5]{2,12})'), "is_a"),
        (re.compile(r'([\u4e00-\u9fa5]{2,8})属于([\u4e00-\u9fa5]{2,12})'), "is_a"),
        (re.compile(r'([\u4e00-\u9fa5]{2,8})有([\u4e00-\u9fa5]{2,8})'), "has_attribute"),
        (re.compile(r'([\u4e00-\u9fa5]{2,8})位于([\u4e00-\u9fa5]{2,8})'), "located_in"),
        (re.compile(r'([\u4e00-\u9fa5]{2,8})用于([\u4e00-\u9fa5]{2,8})'), "used_for"),
        (re.compile(r'([\u4e00-\u9fa5]{2,8})导致([\u4e00-\u9fa5]{2,8})'), "causes"),
        (re.compile(r'([\u4e00-\u9fa5]{2,8})与([\u4e00-\u9fa5]{2,8})(有关|相关|关联)'), "related_to"),
        (re.compile(r'([\u4e00-\u9fa5]{2,8})可以([\u4e00-\u9fa5]{2,8})'), "used_for"),
    ]

    STOP_WORDS = {"这", "那", "什么", "怎么", "一个", "一些", "这个", "那个",
                   "可以", "需要", "应该", "能够", "可能", "因为", "所以"}

    def extract(self, text: str, entity: str = ""
                ) -> List[Tuple[str, str, str, float]]:
        triples: List[Tuple[str, str, str, float]] = []
        for pattern, predicate in self.EXTRACT_PATTERNS:
            for m in pattern.finditer(text):
                g = m.groups()
                subj = g[0].strip() if len(g) >= 1 else ""
                obj = g[-1].strip() if len(g) >= 2 else ""
                if subj in self.STOP_WORDS or obj in self.STOP_WORDS:
                    continue
                if len(subj) < 2 or len(obj) < 2:
                    continue
                if subj == obj:
                    continue

                if entity and subj == entity:
                    triples.append((entity, predicate, obj, 0.80))
                elif not entity:
                    triples.append((subj, predicate, obj, 0.70))

        if len(triples) > 20:
            triples.sort(key=lambda x: -x[3])
            triples = triples[:20]
        return triples


# ═══════════════════════════════════════════════════════════════
# KGActiveExplorer
# ═══════════════════════════════════════════════════════════════

class KGActiveExplorer:
    MAX_DEPTH = 3
    MAX_ACTIONS_PER_ENTITY = 5
    MAX_TRIPLES_PER_EXPLORE = 50

    def __init__(self, dictionary: Dict[str, Dict] = None,
                 web_fetch_fn: Callable = None,
                 kg_storage=None):
        self._dict = dictionary or _ENTITY_DICTIONARY
        self._web_fetch = web_fetch_fn or self._default_web_fetch
        self._kg_storage = kg_storage
        self._extractor = TripleExtractor()
        self._exploration_log: List[ExplorationTrace] = []
        self._entity_triple_cache: OrderedDict = OrderedDict()
        self._cache_max = 200
        self._search_count = 0

    def _default_web_fetch(self, query: str) -> Optional[str]:
        """通过全局网关联网, 不再直接爬取 Google/百度百科 (流量黑洞)"""
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.gateway import WebFetchGateway
            gateway = WebFetchGateway.get_instance()
            result = gateway.fetch(query)
            summary = result.get("summary", "")
            if summary:
                return summary[:500]  # 严格限制返回大小
            return None
        except Exception as e:
            logger.warning("_default_web_fetch 执行失败: %s", e)
            return None

    # ── 主入口 ─────────────────────────────────────────────────

    def explore(self, entity: str, depth: int = 2,
                 query_hint: str = "") -> Tuple[
                     List[Any], ExplorationTrace]:
        cache_key = entity.lower()
        if cache_key in self._entity_triple_cache:
            cached = self._entity_triple_cache[cache_key]
            cached["hit_count"] = cached.get("hit_count", 0) + 1
            return cached["facts"], cached["trace"]

        trace = ExplorationTrace(entity=entity, depth=min(depth, self.MAX_DEPTH))
        all_facts: List[CandidateFact] = []
        triple_sources: Dict[Tuple[str, str, str], float] = {}

        actions = self._plan_actions(entity, depth, query_hint)
        trace.actions = actions

        for action in actions[:self.MAX_ACTIONS_PER_ENTITY]:
            result = self._execute_action(action, entity)
            trace.results.append(result)

            if result.raw_text:
                triples = self._extractor.extract(result.raw_text, entity)
                for subj, pred, obj, conf in triples:
                    key = (subj, pred, obj)
                    triple_sources[key] = max(
                        triple_sources.get(key, 0), conf * (1.0 + 0.1 * len(result.raw_text) / 500))

            for triple_str in result.extracted_triples:
                if len(triple_str) == 3:
                    key = tuple(triple_str)
                    triple_sources[key] = max(triple_sources.get(key, 0), 0.75)

        for (subj, pred, obj), conf in triple_sources.items():
            all_facts.append(CandidateFact(
                entity=subj, attribute=pred, value=obj,
                source="agent_explore", confidence=min(conf, 0.95),
                evidence="%s: %d 来源确认" % (entity, len(trace.results))))

        trace.triples_discovered = len(all_facts)
        self._exploration_log.append(trace)
        if len(self._exploration_log) > 100:
            self._exploration_log.pop(0)

        if len(self._entity_triple_cache) >= self._cache_max:
            self._entity_triple_cache.popitem(last=False)
        self._entity_triple_cache[cache_key] = {
            "facts": all_facts, "trace": trace, "hit_count": 1}

        return all_facts, trace

    # ── 行动规划 ───────────────────────────────────────────────

    def _plan_actions(self, entity: str, depth: int,
                       hint: str = "") -> List[SearchAction]:
        actions: List[SearchAction] = []

        if depth >= 1:
            actions.append(SearchAction(
                action_type="lookup_dict", query=entity,
                reason="词典查找: 获取基本定义和属性", priority=1.0))

        if depth >= 1:
            search_terms = [entity]
            if hint:
                search_terms.append("%s %s" % (entity, hint))
            else:
                search_terms.extend([
                    "%s 是什么" % entity,
                    "%s 定义" % entity,
                ])
            for term in search_terms[:2]:
                actions.append(SearchAction(
                    action_type="search_web", query=term,
                    reason="联网搜索: 获取最新定义和关系", priority=0.8))

        if depth >= 2:
            actions.append(SearchAction(
                action_type="follow_link", query=entity,
                reason="百科深挖: 阅读详细条目获取完整属性", priority=0.6))

            related = self._infer_related_topics(entity)
            for rel in related[:3]:
                actions.append(SearchAction(
                    action_type="search_web",
                    query="%s %s 关系" % (entity, rel),
                    reason="探索关系: %s ↔ %s" % (entity, rel),
                    priority=0.5))

        if depth >= 3:
            actions.append(SearchAction(
                action_type="verify",
                query="%s 最新研究" % entity,
                reason="验证: 获取最新研究/新闻确认", priority=0.3))

        actions.sort(key=lambda a: -a.priority)
        return actions

    def _infer_related_topics(self, entity: str) -> List[str]:
        if entity in self._dict:
            return self._dict[entity].get("related_to", [])

        entity_lower = entity.lower()
        for known, info in self._dict.items():
            related = info.get("related_to", [])
            if entity_lower in [r.lower() for r in related]:
                return [known]

        if self._kg_storage is not None:
            try:
                relations = self._kg_storage.get_relations_of(
                    entity_lower.replace(" ", "_"))
                return [r.object for r in relations[:5]]
            except Exception as e:
                logger.debug("_infer_related_topics 执行失败: %s", e)
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return []

    # ── 行动执行 ───────────────────────────────────────────────

    def _execute_action(self, action: SearchAction,
                         entity: str) -> KGSearchResult:
        result = KGSearchResult(action=action)

        if action.action_type == "lookup_dict":
            result = self._do_lookup(action, entity)

        elif action.action_type == "search_web":
            result = self._do_web_search(action, entity)

        elif action.action_type == "follow_link":
            result = self._do_follow_link(action, entity)

        elif action.action_type == "verify":
            result = self._do_verify(action, entity)

        return result

    def _do_lookup(self, action: SearchAction,
                    entity: str) -> KGSearchResult:
        result = KGSearchResult(action=action)
        info = self._dict.get(entity, {})

        if not info:
            for key, val in self._dict.items():
                if entity.lower() in key.lower() or key.lower() in entity.lower():
                    info = val
                    break

        if info:
            lines = []
            entity_type = info.get("type", [])
            if entity_type:
                lines.append("%s是一种%s。" % (entity, "、".join(entity_type)))

            for rel_type in ("is_a", "has_attribute", "part_of",
                              "located_in", "used_for", "related_to"):
                values = info.get(rel_type, [])
                if values:
                    triples = [(entity, rel_type, v) for v in values]
                    result.extracted_triples.extend(triples)

                    if rel_type == "is_a":
                        lines.append("%s是%s。" % (entity, "、".join(values)))
                    elif rel_type == "has_attribute":
                        lines.append("%s有%s的特点。" % (entity, "、".join(values)))
                    elif rel_type == "related_to":
                        lines.append("%s与%s相关。" % (entity, "、".join(values)))
                    elif rel_type == "used_for":
                        lines.append("%s用于%s。" % (entity, "、".join(values)))

            result.raw_text = "。".join(lines)
        else:
            result.raw_text = "%s是一个概念，词典中暂无收录。" % entity

        self._search_count += 1
        return result

    def _do_web_search(self, action: SearchAction,
                        entity: str) -> KGSearchResult:
        result = KGSearchResult(action=action)

        text = self._web_fetch(action.query)
        if text:
            result.raw_text = text
            result.source_url = "web:%s" % action.query[:50]
        else:
            info = self._dict.get(entity, {})
            if info:
                desc_parts = []
                for rel_type in ("is_a", "has_attribute"):
                    values = info.get(rel_type, [])
                    if values:
                        desc_parts.append("、".join(values))
                result.raw_text = "搜索无结果。根据已有知识: %s%s。" % (
                    entity, "有" + "、".join(desc_parts) if desc_parts else "")

        self._search_count += 1
        return result

    def _do_follow_link(self, action: SearchAction,
                         entity: str) -> KGSearchResult:
        result = KGSearchResult(action=action)

        text = self._web_fetch(entity)
        if text:
            result.raw_text = text

            related_terms = re.findall(
                r'[\u4e00-\u9fa5]{2,6}(?:理论|原理|效应|定律|定理|现象)',
                text)
            seen = set()
            for term in related_terms:
                if term != entity and term not in seen:
                    seen.add(term)
                    result.extracted_triples.append(
                        (entity, "related_to", term))

        self._search_count += 1
        return result

    def _do_verify(self, action: SearchAction,
                    entity: str) -> KGSearchResult:
        result = KGSearchResult(action=action)

        if entity in self._dict:
            result.raw_text = "词典验证: %s 条目已确认 (%d 个属性)" % (
                entity, sum(
                    len(v) for k, v in self._dict[entity].items()
                    if isinstance(v, list)))

        self._search_count += 1
        return result

    # ── 统计 ──────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_explorations": len(self._exploration_log),
            "total_searches": self._search_count,
            "cached_entities": len(self._entity_triple_cache),
            "dictionary_entries": len(self._dict),
            "recent_explorations": [
                t.to_dict() for t in self._exploration_log[-5:]
            ],
        }

    def add_dictionary_entry(self, entity: str,
                              info: Dict[str, Any]) -> bool:
        if entity in self._dict:
            existing = self._dict[entity]
            for key, values in info.items():
                if key in existing and isinstance(values, list):
                    existing[key] = list(set(existing[key] + values))
                else:
                    existing[key] = values
            return True
        self._dict[entity] = info
        return True

    def clear_cache(self):
        self._entity_triple_cache.clear()


__all__ = ["KGActiveExplorer", "SearchAction", "SearchResult",
           "ExplorationTrace", "TripleExtractor"]
