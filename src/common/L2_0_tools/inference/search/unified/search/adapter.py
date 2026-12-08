# -*- coding: utf-8 -*-
"""
统一搜索适配器 — 参考 AnySearch 分层路由架构
=============================================

参考设计: AnySearch Skill (https://github.com/anysearch-ai/anysearch-skill)
本地实现: RealWebFetcher + intent_routing + batch_parallel

三层路由体系:
  Layer 1: intent_classify       → 查询意图分类 (general/code/finance/academic/...)
  Layer 2: source_select         → 选择最优搜索源 (DDG/Wiki/LocalKG/CodeSearch)
  Layer 3: result_format         → 统一结构化输出 + 知识源标注

核心优化（对比原有 RealWebFetcher 单独使用）:
  - 意图自动路由: 不再所有查询都走 DDG+Wiki 双轨
  - 批量并行: 最多 5 个查询并行发送
  - 单例模式: 消除 6 处重复实例化
  - 知识图谱回退: 本地 KG 已有数据不走联网
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import concurrent.futures
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


from common.L1_0_definitions.types.system.search_domain_types import SearchDomain


class SearchSource(Enum):
    DUCKDUCKGO = "duckduckgo"
    WIKIPEDIA = "wikipedia"
    LOCAL_KG = "knowledge_graph"
    NONE = "none"


@dataclass
class UnifiedSearchResult:
    query: str
    domain: str
    source: str
    summary: str = ""
    urls: List[str] = field(default_factory=list)
    snippets: List[str] = field(default_factory=list)
    length: int = 0
    duration_ms: float = 0.0
    score: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "domain": self.domain,
            "source": self.source,
            "summary": self.summary[:2000] if self.summary else "",
            "urls": self.urls[:5],
            "snippets": self.snippets[:3],
            "length": self.length,
            "duration_ms": self.duration_ms,
            "score": self.score,
            "extra": self.extra,
        }


from common.L2_0_tools.inference.search.anysearch_adapter import BatchSearchResult


# ── 意图模式表 ──
_INTENT_PATTERNS: Dict[str, SearchDomain] = {
    r"(代码|code|python|javascript|java|rust|golang|typescript|bug|error|exception|debug|syntax|api\s+doc|函数|class\s+定义)": SearchDomain.CODE,
    r"(股票|股价|市值|财报|基金|期货|汇率|crypto|比特币|以太坊|ticker|nasdaq|ipo|dividend|利润|营收)": SearchDomain.FINANCE,
    r"(论文|doi|研究|journal|conference|arxiv|pubmed|文献|综述|实验|方法学|随机对照)": SearchDomain.ACADEMIC,
    r"(新闻|最新|报道|突发|刚刚|今天|昨日|本周|记者|社论)": SearchDomain.NEWS,
    r"(疾病|药物|疗效|症状|诊断|治疗|临床|副作用|疫苗|手术|预后|流行病|公卫)": SearchDomain.HEALTH,
    r"(法律|判决|法案|法规|条例|宪法|刑法|民法|版权|专利|侵权|诉讼|仲裁|条款)": SearchDomain.LEGAL,
    r"(酒店|机票|景点|攻略|签证|汇率|时差|天气|路线|航班)": SearchDomain.TRAVEL,
    r"(维基|百科|定义|是什么意思|什么叫|解释|概念|是什么|概述|简介)": SearchDomain.ENCYCLOPEDIA,
}


class UnifiedSearchAdapter(ToolBase):
    """统一搜索适配器 — 单例模式

    使用:
        adapter = UnifiedSearchAdapter.get_instance()
        result = adapter.search("量子计算")
        batch = adapter.batch_search(["AAPL 股价", "量子计算论文"])
    """

    _instance: Optional["UnifiedSearchAdapter"] = None
    _lock = None

    def __init__(self, max_workers: int = 5):
        self._fetcher: Optional[Any] = None
        self._kg: Optional[Any] = None
        self._max_workers = max(max_workers, 1)
        self._search_count = 0
        self._cache: Dict[str, SearchResult] = {}
        self._cache_max = 200

    @classmethod
    def get_instance(cls) -> "UnifiedSearchAdapter":
        if cls._lock is None:
            import threading
            cls._lock = threading.Lock()
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls):
        with cls._lock:
            cls._instance = None

    def _get_fetcher(self):
        if self._fetcher is None:
            try:
                from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
                self._fetcher = RealWebFetcher(max_results=5)
            except Exception as e:
                logger.warning("RealWebFetcher 不可用: %s", e)
                self._fetcher = None
        return self._fetcher

    def _get_kg(self):
        if self._kg is None:
            try:
                import importlib
                kg_mod = importlib.import_module("common.L4_0_engines.knowledge.graph")
                self._kg = kg_mod.KnowledgeGraph() if hasattr(kg_mod, "KnowledgeGraph") else None
            except Exception:
                self._kg = None
        return self._kg

    # ═══════════════════════════════════════════════════
    #  Layer 1: 意图分类
    # ═══════════════════════════════════════════════════

    def classify_intent(self, query: str) -> SearchDomain:
        """自动识别查询意图 → 返回最佳搜索域"""
        q = query.lower().strip()
        for pattern, domain in _INTENT_PATTERNS.items():
            if re.search(pattern, q):
                return domain
        return SearchDomain.GENERAL

    # ═══════════════════════════════════════════════════
    #  Layer 2: 源选择
    # ═══════════════════════════════════════════════════

    def select_source(self, domain: SearchDomain) -> List[SearchSource]:
        """根据意图域选择最优搜索源"""
        if domain == SearchDomain.ENCYCLOPEDIA:
            return [SearchSource.WIKIPEDIA, SearchSource.DUCKDUCKGO]
        if domain == SearchDomain.CODE:
            return [SearchSource.DUCKDUCKGO, SearchSource.LOCAL_KG]
        if domain == SearchDomain.ACADEMIC:
            return [SearchSource.WIKIPEDIA, SearchSource.DUCKDUCKGO]
        if domain == SearchDomain.LOCAL_KG:
            return [SearchSource.LOCAL_KG]
        return [SearchSource.DUCKDUCKGO, SearchSource.WIKIPEDIA]

    # ═══════════════════════════════════════════════════
    #  Layer 3: 统一搜索入口
    # ═══════════════════════════════════════════════════

    def search(self, query: str, domain: Optional[str] = None,
               max_results: int = 5) -> SearchResult:
        """单一查询 — 自动意图路由

        Args:
            query: 搜索查询字符串
            domain: 可选手动指定域 (覆盖自动分类)
            max_results: 最大结果数
        """
        self._search_count += 1

        # 缓存命中
        cache_key = f"{query}:{domain or ''}"
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            logger.debug("搜索缓存命中: %s", query[:40])
            return cached

        t0 = time.time()
        intent = SearchDomain(domain) if domain else self.classify_intent(query)
        sources = self.select_source(intent)

        result = SearchResult(query=query, domain=intent.value, source="none")

        # 1) 本地知识图谱回退
        if SearchSource.LOCAL_KG in sources:
            kg_result = self._search_kg(query)
            if kg_result:
                result = kg_result
                result.domain = intent.value
                result.duration_ms = (time.time() - t0) * 1000
                self._add_cache(cache_key, result)
                return result

        # 2) 联网搜索
        fetcher = self._get_fetcher()
        if fetcher:
            raw = fetcher.fetch(query)
            result = SearchResult(
                query=query,
                domain=intent.value,
                source=raw.get("source", "none"),
                summary=raw.get("summary", ""),
                urls=raw.get("urls", []),
                snippets=raw.get("snippets", []),
                length=raw.get("length", 0),
                duration_ms=(time.time() - t0) * 1000,
                score=self._score_result(raw, intent),
            )

        result.duration_ms = (time.time() - t0) * 1000
        self._add_cache(cache_key, result)
        return result

    def batch_search(self, queries: List[str],
                     shared_domain: Optional[str] = None) -> BatchSearchResult:
        """批量并行搜索 — 最多 5 个查询

        Args:
            queries: 查询列表 (1-5 个)
            shared_domain: 共享搜索域
        """
        if len(queries) > 5:
            queries = queries[:5]

        t0 = time.time()
        results: List[SearchResult] = []

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(queries), self._max_workers)
        ) as executor:
            futures = {
                executor.submit(self.search, q, shared_domain): i
                for i, q in enumerate(queries) if q
            }
            placeholder = [None] * len(queries)
            for future in concurrent.futures.as_completed(futures):
                idx = futures[future]
                try:
                    placeholder[idx] = future.result(timeout=30)
                except Exception as e:
                    placeholder[idx] = SearchResult(
                        query=queries[idx], domain="error",
                        source="error", summary=str(e)[:200],
                    )
            results = [r for r in placeholder if r is not None]

        source_dist: Dict[str, int] = {}
        for r in results:
            source_dist[r.source] = source_dist.get(r.source, 0) + 1

        return BatchSearchResult(
            queries=queries,
            results=results,
            total_ms=(time.time() - t0) * 1000,
            source_distribution=source_dist,
        )

    def search_by_domain(self, query: str, domain: str) -> SearchResult:
        """按指定域搜索 — 跳过意图分类"""
        return self.search(query, domain=domain)

    def get_sub_domains(self) -> Dict[str, List[str]]:
        """列出可用搜索域及其子域"""
        return {
            "general": ["web", "news"],
            "code": ["github", "stackoverflow", "docs"],
            "finance": ["stock", "market", "crypto"],
            "academic": ["paper", "journal", "arxiv"],
            "news": ["breaking", "headlines"],
            "health": ["disease", "drug", "clinical"],
            "legal": ["law", "patent", "case"],
            "travel": ["flight", "hotel", "destination"],
            "encyclopedia": ["wiki", "definition"],
        }

    # ── 内部方法 ──

    def _search_kg(self, query: str) -> Optional[SearchResult]:
        kg = self._get_kg()
        if kg is None:
            return None
        try:
            if hasattr(kg, "query"):
                triples = kg.query(query, top_k=3)
            elif hasattr(kg, "search"):
                triples = kg.search(query)
            else:
                return None
            if not triples:
                return None
            summary = "; ".join(
                f"{t[0]} -> {t[1]} -> {t[2]}" if len(t) >= 3 else str(t)
                for t in triples[:5]
            )
            return SearchResult(
                query=query, domain="knowledge_graph", source="knowledge_graph",
                summary=summary, length=len(summary), score=0.8,
            )
        except Exception:
            return None

    def _score_result(self, raw: Dict[str, Any], intent: SearchDomain) -> float:
        """结果质量评分 (0-1)"""
        score = 0.5
        if raw.get("source") == "duckduckgo":
            score = 0.7
        elif raw.get("source") == "wikipedia" and intent == SearchDomain.ENCYCLOPEDIA:
            score = 0.9
        urls = raw.get("urls", [])
        if urls:
            score += min(len(urls) * 0.03, 0.15)
        length = raw.get("length", 0)
        if length > 500:
            score += 0.1
        return min(score, 1.0)

    def _add_cache(self, key: str, result: SearchResult):
        self._cache[key] = result
        if len(self._cache) > self._cache_max:
            oldest = next(iter(self._cache))
            del self._cache[oldest]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_searches": self._search_count,
            "cache_size": len(self._cache),
            "intent_counts": {},
            "fetcher_stats": self._get_fetcher().get_statistics() if self._get_fetcher() else {},
        }


__all__ = [
    "UnifiedSearchAdapter",
    "SearchDomain",
    "SearchSource",
    "BatchSearchResult",
]
