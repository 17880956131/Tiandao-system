# -*- coding: utf-8 -*-
"""KGOpenGenerator — LLM驱动的开放知识生成与词典提炼引擎

核心思路:
  EDC (Extract-Define-Canonicalize) 三阶段管道:
    1. Extract:  从词典/百科/文本中开放提取候选三元组
    2. Define:   对每个候选进行模式定义（归属/属性/用途/关系）
    3. Canonicalize: 规范化为标准关系类型（is_a/has_attribute/used_for/related_to）

  OpenGloss 思路: 构建综合词典资源 → 统一知识来源 → 机器可理解

适用场景:
  - 从专业文档/百科/词典定义中半自动构建初始知识库
  - 从大量非结构化文本中快速提炼结构化知识
  - 作为 KGActiveExplorer 的词典补充源

集成:
  KGLearner → KGOpenGenerator.generate(entity, text)
  → 返回 CandidateFact → KGLearner 写入 KG

用法:
  gen = KGOpenGenerator()
  facts = gen.generate("量子比特", "量子比特是量子计算的基本单元...")
"""


from __future__ import annotations

import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.types.knowledge.graph.candidate_fact import CandidateFact
from common.L1_0_definitions.types.kg.open.types import (
    CanonicalRelation,
    ExtractedFragment,
    CanonicalizedTriple,
)


logger = logging.getLogger("KGOpenGenerator")


# ═══════════════════════════════════════════════════════════════
# 数据模型（纯类型已下沉到 L1，本地仅保留含业务方法的类型）
# ═══════════════════════════════════════════════════════════════

from common.L1_0_definitions.types.kg.open.types import GenerateSession


# ═══════════════════════════════════════════════════════════════
# 词典 — 全局概念词典（可运行时扩充）
# ═══════════════════════════════════════════════════════════════

_GLOBAL_DICTIONARY: Dict[str, Dict[str, Any]] = {
    "苹果": {
        "definition": "蔷薇科苹果属落叶乔木的果实，也是全球市值最高的科技公司之一。",
        "category": ["水果"],
        "attributes": {"颜色": "红色/绿色", "味道": "酸甜", "形状": "圆形"},
        "relations": {"属于": ["水果", "蔷薇科"], "富含": ["维生素C", "膳食纤维"],
                       "相关": ["牛顿", "乔布斯"]},
    },
    "人工智能": {
        "definition": "研究、开发用于模拟和扩展人类智能的理论与技术系统的学科。",
        "category": ["计算机科学", "工程"],
        "attributes": {"核心": "机器学习", "范式": ["符号主义", "连接主义", "行为主义"]},
        "relations": {"属于": ["计算机科学"], "包括": ["机器学习", "深度学习", "强化学习"],
                       "应用": ["自然语言处理", "计算机视觉", "自动驾驶"]},
    },
    "神经网络": {
        "definition": "受生物神经系统启发的计算模型，由大量相互连接的节点组成。",
        "category": ["机器学习"],
        "attributes": {"结构": "多层", "学习方式": "反向传播", "激活函数": ["ReLU", "Sigmoid"]},
        "relations": {"属于": ["机器学习", "深度学习"], "相关": ["卷积", "Transformer", "注意力"],
                       "应用": ["图像分类", "语言模型"]},
    },
    "知识图谱": {
        "definition": "用图结构表示实体间语义关系的知识库。",
        "category": ["知识工程", "人工智能"],
        "attributes": {"组成": ["实体", "关系", "属性"], "表示": ["三元组(S,P,O)"],
                       "构建方式": ["自底向上", "自顶向下"]},
        "relations": {"属于": ["知识工程", "语义网"], "相关": ["本体论", "RDF", "图数据库"],
                       "应用": ["搜索引擎", "推荐系统", "问答系统"]},
    },
    "天道系统": {
        "definition": "基于九层一体架构的认知代理系统，支持感知、认知、执行、学习闭环。",
        "category": ["人工智能系统"],
        "attributes": {"架构": "九层一体", "机制": ["三线验证", "持续学习", "配置驱动"]},
        "relations": {"包括": ["天网感知", "天工执行", "天规约束", "天仓存储",
                             "天眼监控", "天矛攻击", "天盾防御", "天兵代理", "天牢惩戒"],
                       "使用": ["知识图谱", "认知矩阵", "世界模型"],
                       "特点": ["模块化", "配置驱动", "闭环验证"]},
    },
}


# ═══════════════════════════════════════════════════════════════
# 关系模式映射 — 中文词汇 → 规范关系类型
# ═══════════════════════════════════════════════════════════════

_RELATION_MAP: Dict[str, str] = {
    "是": "is_a", "属于": "is_a", "是一种": "is_a", "指": "is_a",
    "定义为": "is_a", "称为": "is_a",
    "有": "has_attribute", "具有": "has_attribute", "拥有": "has_attribute",
    "包括": "part_of", "包含": "part_of", "组成": "part_of", "构成": "part_of",
    "位于": "located_in", "在": "located_in", "处于": "located_in",
    "导致": "causes", "引起": "causes", "造成": "causes",
    "用于": "used_for", "用来": "used_for", "用途": "used_for", "应用于": "used_for",
    "相关": "related_to", "关联": "related_to", "有关": "related_to",
    "即": "synonym", "又称": "synonym", "别名": "synonym",
    "生产": "produces", "制造": "produces", "产生": "produces",
    "消耗": "consumes", "依赖": "consumes",
    "测量": "measured_by", "单位": "measured_by",
    "发现": "discovered_by", "提出": "discovered_by", "发明": "discovered_by",
}


# ═══════════════════════════════════════════════════════════════
# Phase 1: Extract — 开放抽取
# ═══════════════════════════════════════════════════════════════

class OpenExtractor:

    UNIVERSAL_PATTERNS = [
        (re.compile(
            r'([\u4e00-\u9fa5A-Za-z]{2,20})(?:是|指|即|称为|定义为|属于)(?:一种|一个|一类)?'
            r'([\u4e00-\u9fa5A-Za-z/，,、 ]{2,40})[。；，,]'),
         "是/指/属于"),

        (re.compile(
            r'([\u4e00-\u9fa5A-Za-z]{2,20})(?:有|具有|拥有|具备)'
            r'([\u4e00-\u9fa5A-Za-z]{2,20}(?:、[\u4e00-\u9fa5A-Za-z]{2,20})*)'),
         "有/具有"),

        (re.compile(
            r'([\u4e00-\u9fa5A-Za-z]{2,20})(?:用于|用来|应用于|用途为)'
            r'([\u4e00-\u9fa5A-Za-z/，,、 ]{2,40})[。；，,]'),
         "用于/应用"),

        (re.compile(
            r'([\u4e00-\u9fa5A-Za-z]{2,20})(?:由|从)([\u4e00-\u9fa5A-Za-z]{2,20})'
            r'(?:组成|构成)'),
         "由...组成"),

        (re.compile(
            r'([\u4e00-\u9fa5A-Za-z]{2,20})(?:包括|包含)'
            r'([\u4e00-\u9fa5A-Za-z/，,、 ]{2,60})[。；，]'),
         "包括/包含"),
    ]

    RELATION_KEYWORDS = {
        "是": "is_a", "属于": "is_a", "指": "is_a", "定义为": "is_a",
        "有": "has_attribute", "具有": "has_attribute",
        "用于": "used_for", "应用": "used_for",
        "组成": "part_of", "构成": "part_of",
        "包括": "part_of", "包含": "part_of",
        "导致": "causes",
        "位于": "located_in",
        "相关": "related_to", "关联": "related_to",
        "发现": "discovered_by",
    }

    def extract(self, text: str, entity: str = ""
                ) -> List[ExtractedFragment]:
        fragments: List[ExtractedFragment] = []

        sentences = re.split(r'[。；\n]', text)
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 6:
                continue

            for pattern, pattern_name in self.UNIVERSAL_PATTERNS:
                for m in pattern.finditer(sent):
                    g = m.groups()
                    if len(g) < 2:
                        continue
                    subj = g[0].strip()
                    rest = g[1].strip()

                    for kw, hint in self.RELATION_KEYWORDS.items():
                        if kw in pattern_name or kw in sent[
                                m.start():m.start() + 20]:
                            values = [v.strip() for v in re.split(
                                r'[、，, ]+', rest) if len(v.strip()) >= 2]

                            for val in values[:8]:
                                fragments.append(ExtractedFragment(
                                    text=rest[:100], entity=subj,
                                    relation_hint=hint, value=val,
                                    confidence=0.6, source_sentence=sent[:120]))
                            break

        if entity:
            for pattern, pattern_name in self.UNIVERSAL_PATTERNS:
                for m in pattern.finditer(text):
                    g = m.groups()
                    subj = g[0].strip()
                    rest = g[1].strip() if len(g) >= 2 else ""
                    if subj != entity and entity not in subj:
                        continue
                    for kw, hint in self.RELATION_KEYWORDS.items():
                        if kw in text[m.start():m.start() + 30]:
                            values = [v.strip() for v in re.split(
                                r'[、，, ]+', rest) if 2 <= len(v.strip()) <= 20]
                            for val in values[:5]:
                                fragments.append(ExtractedFragment(
                                    text=rest[:100], entity=entity,
                                    relation_hint=hint, value=val,
                                    confidence=0.75,
                                    source_sentence=m.group()[:150]))

        if len(fragments) > 30:
            fragments.sort(key=lambda f: -f.confidence)
            fragments = fragments[:30]
        return fragments


# ═══════════════════════════════════════════════════════════════
# Phase 2: Define — 模式定义
# ═══════════════════════════════════════════════════════════════

class FragmentDefiner:

    def define(self, fragment: ExtractedFragment) -> Optional[
            CanonicalizedTriple]:
        pred = _RELATION_MAP.get(fragment.relation_hint, "related_to")

        confidence = fragment.confidence
        if fragment.relation_hint in ("是", "属于", "定义为"):
            confidence *= 1.0
        elif fragment.relation_hint in ("有", "具有"):
            confidence *= 0.95
        elif fragment.relation_hint in ("用于", "应用"):
            confidence *= 0.90
        elif fragment.relation_hint in ("组成", "构成", "包括"):
            confidence *= 0.85
        else:
            confidence *= 0.80

        if len(fragment.value) > 20:
            confidence *= 0.85

        if fragment.value in {"一个", "一种", "一类", "这些", "那些"}:
            return None

        if not re.search(r'[\u4e00-\u9fa5A-Za-z]', fragment.value):
            return None

        return CanonicalizedTriple(
            subject=fragment.entity, predicate=pred,
            object=fragment.value,
            confidence=round(min(confidence, 0.95), 3),
            evidence=fragment.source_sentence,
            source="open_generator",
        )


# ═══════════════════════════════════════════════════════════════
# Phase 3: Canonicalize — 规范化
# ═══════════════════════════════════════════════════════════════

class TripleCanonicalizer:
    """将 Define 阶段输出的三元组进行规范化合并"""

    CONFLICTING_PAIRS = {
        ("is_a", "has_attribute"): False,
        ("is_a", "related_to"): False,
        ("has_attribute", "related_to"): False,
        ("part_of", "is_a"): True,
    }

    def canonicalize(self, triples: List[CanonicalizedTriple]
                      ) -> List[CanonicalizedTriple]:
        merged: Dict[Tuple[str, str, str], CanonicalizedTriple] = {}
        for t in triples:
            key = (t.subject, t.predicate, t.object)
            if key in merged:
                existing = merged[key]
                existing.confidence = round(
                    max(existing.confidence, t.confidence) * 1.05, 3)
                existing.confidence = min(existing.confidence, 0.98)
                if len(t.evidence) > len(existing.evidence):
                    existing.evidence = t.evidence
            else:
                merged[key] = t

        for k1, t1 in list(merged.items()):
            for k2, t2 in list(merged.items()):
                if k1 >= k2:
                    continue
                if t1.subject != t2.subject or t1.predicate != t2.predicate:
                    continue
                if t1.object.lower() == t2.object.lower():
                    merged[k1].confidence = max(t1.confidence, t2.confidence)
                    if k2 in merged:
                        del merged[k2]

        conflicts = self._detect_conflicts(list(merged.values()))
        for c in conflicts:
            if c in merged:
                merged[c].confidence *= 0.5

        result = list(merged.values())
        result.sort(key=lambda t: -t.confidence)
        return result

    def _detect_conflicts(self, triples: List[CanonicalizedTriple]
                           ) -> List[Tuple[str, str, str]]:
        conflicting: List[Tuple[str, str, str]] = []
        for i in range(len(triples)):
            for j in range(i + 1, len(triples)):
                t1, t2 = triples[i], triples[j]
                if t1.subject != t2.subject:
                    continue
                pair = (t1.predicate, t2.predicate)
                if pair in self.CONFLICTING_PAIRS:
                    if self.CONFLICTING_PAIRS[pair]:
                        conflicting.append(
                            (t1.subject, t1.predicate, t1.object))
                        conflicting.append(
                            (t2.subject, t2.predicate, t2.object))
        return conflicting


# ═══════════════════════════════════════════════════════════════
# KGOpenGenerator — 统一入口
# ═══════════════════════════════════════════════════════════════

class KGOpenGenerator:
    CONFIDENCE_THRESHOLD = 0.30

    def __init__(self, dictionary: Dict[str, Dict] = None):
        self._dict = dictionary or _GLOBAL_DICTIONARY
        self._extractor = OpenExtractor()
        self._definer = FragmentDefiner()
        self._canonicalizer = TripleCanonicalizer()
        self._sessions: List[GenerateSession] = []
        self._triple_cache: OrderedDict = OrderedDict()
        self._cache_max = 200

    # ── 主入口 ─────────────────────────────────────────────────

    def generate(self, entity: str, text: str = "",
                  force: bool = False) -> Tuple[List[Any], GenerateSession]:
        cache_key = entity.lower()
        if not force and cache_key in self._triple_cache:
            cached = self._triple_cache[cache_key]
            return cached["facts"], cached["session"]

        session = GenerateSession(entity=entity, input_text=text)

        if not text:
            text = self._dict_to_text(entity)

        fragments = self._extractor.extract(text, entity)
        session.fragments = fragments

        canons: List[CanonicalizedTriple] = []
        for frag in fragments:
            canon = self._definer.define(frag)
            if canon and canon.confidence >= self.CONFIDENCE_THRESHOLD:
                canons.append(canon)

        canons = self._canonicalizer.canonicalize(canons)
        session.canon_triples = canons

        facts: List[CandidateFact] = []
        for c in canons:
            facts.append(CandidateFact(
                entity=c.subject, attribute=c.predicate,
                value=c.object, source="open_generator",
                confidence=c.confidence, evidence=c.evidence))

        self._sessions.append(session)
        if len(self._sessions) > 50:
            self._sessions.pop(0)

        if len(self._triple_cache) >= self._cache_max:
            self._triple_cache.popitem(last=False)
        self._triple_cache[cache_key] = {
            "facts": facts, "session": session}

        return facts, session

    # ── 词典辅助 ───────────────────────────────────────────────

    def _dict_to_text(self, entity: str) -> str:
        info = self._dict.get(entity, {})

        if not info:
            for key, val in self._dict.items():
                if entity.lower() in key.lower() or key.lower() in entity.lower():
                    info = val
                    break

        if not info:
            return entity

        parts = []

        definition = info.get("definition", "")
        if definition:
            parts.append(definition)

        category = info.get("category", [])
        if category:
            cats = "、".join(category) if isinstance(category, list) else str(category)
            parts.append("%s属于%s。" % (entity, cats))

        attributes = info.get("attributes", {})
        if attributes:
            for attr_name, attr_val in attributes.items():
                if isinstance(attr_val, list):
                    parts.append("%s的%s包括%s。" % (
                        entity, attr_name, "、".join(attr_val)))
                else:
                    parts.append("%s的%s是%s。" % (
                        entity, attr_name, attr_val))

        relations = info.get("relations", {})
        if relations:
            for rel_name, rel_vals in relations.items():
                if isinstance(rel_vals, list):
                    parts.append("%s%s%s。" % (
                        entity, rel_name, "、".join(rel_vals)))

        return "。".join(parts) + "。"

    def add_dictionary_entry(self, entity: str,
                              definition: str = "",
                              category: List[str] = None,
                              attributes: Dict[str, Any] = None,
                              relations: Dict[str, List[str]] = None):
        if entity in self._dict:
            existing = self._dict[entity]
            for key, val in [("definition", definition), ("category", category),
                              ("attributes", attributes), ("relations", relations)]:
                if val and key in existing:
                    if isinstance(val, dict) and isinstance(existing.get(key), dict):
                        existing[key].update(val)
                    elif isinstance(val, list) and isinstance(existing.get(key), list):
                        existing[key] = list(set(existing[key] + val))
                    else:
                        existing[key] = val
            return True

        self._dict[entity] = {
            "definition": definition,
            "category": category or [],
            "attributes": attributes or {},
            "relations": relations or {},
        }
        return True

    def generate_batch(self, entries: List[Tuple[str, str]]
                        ) -> Dict[str, Any]:
        results = {}
        for entity, text in entries:
            facts, session = self.generate(entity, text)
            results[entity] = {
                "facts_count": len(facts),
                "session": session.to_dict(),
            }
        return results

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_sessions": len(self._sessions),
            "dictionary_entries": len(self._dict),
            "cached_entities": len(self._triple_cache),
            "recent_sessions": [
                s.to_dict() for s in self._sessions[-5:]
            ],
        }

    def export_dictionary(self) -> Dict[str, Dict]:
        return dict(self._dict)

    def clear_cache(self):
        self._triple_cache.clear()


__all__ = ["KGOpenGenerator", "ExtractedFragment",
           "CanonicalizedTriple", "GenerateSession",
           "CanonicalRelation", "OpenExtractor",
           "FragmentDefiner", "TripleCanonicalizer"]
