# -*- coding: utf-8 -*-
"""
AnySearch 统一搜索适配器 — KG → AnySearch → DuckDuckGo 三级 fallback
======================================================================

对标 AnySearch (anysearch.com, Agent-Native):

  核心特性:
    1. 三级 fallback 链: KnowledgeGraph → AnySearch API → DuckDuckGo
    2. Markdown 结构化输出 (对标 AnySearch 减少 token 浪费)
    3. 跨域重排 (Cross-Domain Reranking)
    4. 批量并行搜索 (最多 5 个并发)
    5. 结果缓存 + 来源标注 + 质量评分

  AnySearch 基准数据 (对标):
    准确率: 76.4% (FreshQA 80.0%)
    延迟: 47.8s 端到端
    场景评分: 8.9/10 (安全/代码/旅行/竞品/公卫)

  Tiandao 增强:
    与 SearchIntentRouter 联动 → 23 域智能路由
    与 KnowledgeGraph 联动 → 本地缓存优先
    与 RealWebFetcher 联动 → 兜底搜索

  三级 fallback 策略:
    1. KnowledgeGraph (本地)  → 即时, 免费, 可能不完整
    2. AnySearch API (云端)   → 高质量, 需要 API key
    3. DuckDuckGo (匿名)      → 免费, 覆盖广, 较慢

  对标 AnySearch 的 "Zero Retention Execution":
    - 查询日志仅在本地内存缓存, 不持久化
    - 无遥测/无追踪

用法:
  adapter = AnySearchAdapter.get_instance()
  adapter.set_api_key("anysearch_key_xxx")  # 可选

  # 智能搜索 (自动路由)
  result = adapter.smart_search("Python asyncio 并发模型原理")

  # Markdown 格式输出
  md = result.to_markdown()

  # 批量搜索
  batch = adapter.batch_search(["量子纠缠", "2025年GDP增长率"])

  # 场景化搜索 (对标 AnySearch 5场景评测)
  result = adapter.scenario_search("安全告警分析", scenario="security")
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import hashlib
import json
import logging
import re
import time
import threading
import concurrent.futures
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.request import Request as URLRequest
from urllib.request import urlopen
from urllib.error import URLError
from urllib.parse import urlencode

from common.L3_0_base.base.service.service_locator import get_service

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  数据模型
# ═══════════════════════════════════════════════

class SourceLevel(ToolBase):
    KG = "knowledge_graph"       # 一级 fallback
    ANYSEARCH = "anysearch"      # 二级 fallback (API)
    DUCKDUCKGO = "duckduckgo"   # 三级 fallback
    NONE = "none"


@dataclass
class SearchHit:
    """搜索命中项"""
    title: str = ""
    url: str = ""
    snippet: str = ""
    score: float = 0.0
    source: str = SourceLevel.NONE
    domain: str = "general"
    cached: bool = False
    timestamp: float = 0.0


@dataclass
class SmartSearchResult:
    """智能搜索结果 — 对标 AnySearch 结构化输出"""
    query: str = ""
    domain: str = "general"
    domain_name: str = "通用"
    source_level: str = SourceLevel.NONE
    hits: List[SearchHit] = field(default_factory=list)
    summary: str = ""
    answer_snippet: str = ""
    confidence: float = 0.0
    duration_ms: float = 0.0
    is_cached: bool = False
    cross_domain_hits: List[SearchHit] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        """Markdown 结构输出 — 对标 AnySearch "减少 token 浪费"

        为 AI Agent 优化的结构化格式:
          - 答案优先 (answer_snippet 在最前)
          - 来源标注 (每条命中标注 source)
          - 简洁 (少废话, 多链接)
        """
        lines = []

        lines.append(f"## {self.domain_name}搜索: {self.query}")
        lines.append("")

        if self.answer_snippet:
            lines.append(f"**答案**: {self.answer_snippet}")
            lines.append("")

        if self.summary:
            lines.append(self.summary)
            lines.append("")

        lines.append(f"**来源级别**: {self.source_level} | "
                     f"**置信度**: {self.confidence:.0%} | "
                     f"**耗时**: {self.duration_ms:.0f}ms")
        lines.append("")

        for i, hit in enumerate(self.hits[:5]):
            src_tag = "[缓存]" if hit.cached else f"[{hit.source}]"
            lines.append(f"{i+1}. **{hit.title}** {src_tag}")
            if hit.snippet:
                lines.append(f"   {hit.snippet[:200]}")
            lines.append(f"   🔗 {hit.url}")
            lines.append("")

        if self.cross_domain_hits:
            lines.append("---")
            lines.append("### 跨域关联结果")
            lines.append("")
            for hit in self.cross_domain_hits[:3]:
                lines.append(f"- [{hit.domain}] {hit.title} — {hit.snippet[:100]}")
            lines.append("")

        return "\n".join(lines)

    def to_context_chunk(self, max_chars: int = 800) -> str:
        """紧凑上下文 — 对标 AnySearch token 优化"""
        parts = []
        if self.answer_snippet:
            parts.append(self.answer_snippet[:300])
        for h in self.hits[:3]:
            parts.append(f"{h.title}: {h.snippet[:150]}")
        full = "\n".join(parts)
        return full[:max_chars]

    def to_dict(self) -> Dict:
        return {
            "query": self.query, "domain": self.domain,
            "source": self.source_level, "confidence": round(self.confidence, 3),
            "n_hits": len(self.hits), "duration_ms": self.duration_ms,
            "answer": self.answer_snippet[:300],
            "hits": [{"title": h.title, "url": h.url, "snippet": h.snippet[:200]}
                     for h in self.hits[:5]],
        }


@dataclass
class BatchSearchResult:
    queries: List[str]
    results: List[SmartSearchResult]
    total_ms: float = 0.0
    source_distribution: Dict[str, int] = field(default_factory=dict)


# ═══════════════════════════════════════════════
#  AnySearchAdapter
# ═══════════════════════════════════════════════

class AnySearchAdapter(ToolBase):
    """AnySearch 统一搜索适配器 — 三级 fallback + Markdown 输出

    单例模式 + 线程安全。

    使用:
      adapter = AnySearchAdapter.get_instance()
      adapter.set_api_key("anysearch_xxx")
      result = adapter.smart_search("量子计算")
    """

    _instance: Optional["AnySearchAdapter"] = None
    _lock = None

    _ANYSEARCH_API_BASE = "https://api.anysearch.ai/v1"
    _CACHE_MAX = 300
    _CACHE_TTL_S = 1800

    def __init__(self, max_workers: int = 5):
        self._api_key: str = ""
        self._router = None          # SearchIntentRouter
        self._kg = None              # KnowledgeGraph
        self._fetcher: Any = None    # RealWebFetcher
        self._max_workers = max(max_workers, 1)
        self._search_count = 0
        self._cache: Dict[str, SmartSearchResult] = {}
        self._cache_queue: deque = deque()
        self._kg_enabled = True
        self._api_enabled = False    # 需要 API key 才启用

    @classmethod
    def get_instance(cls) -> "AnySearchAdapter":
        if cls._lock is None:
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

    def set_api_key(self, key: str):
        self._api_key = key
        self._api_enabled = bool(key)

    def set_kg(self, kg):
        self._kg = kg

    def _get_router(self):
        if self._router is None:
            _sir = get_service("search_intent_router")
            if _sir and "SearchIntentRouter" in _sir:
                self._router = _sir["SearchIntentRouter"]()
            else:
                self._router = None
        return self._router

    def _get_fetcher(self):
        if self._fetcher is None:
            try:
                from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
                self._fetcher = RealWebFetcher(max_results=5)
            except Exception as e:
                logger.debug("RealWebFetcher 不可用: %s", e)
        return self._fetcher

    # ═══════════════════════════════════════════════
    #  智能搜索
    # ═══════════════════════════════════════════════

    def smart_search(self, query: str,
                      domain_name: str = None,
                      max_hits: int = 5,
                      use_cache: bool = True) -> SmartSearchResult:
        """智能搜索 — 对标 AnySearch UnifiedSearch 入口

        Args:
            query: 搜索查询
            domain_name: 手动指定域 (None = 自动路由)
            max_hits: 最大命中数
            use_cache: 是否使用缓存
        """
        t0 = time.time()
        self._search_count += 1

        # 缓存查询
        cache_key = hashlib.md5(query.encode()).hexdigest()[:12]
        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            if time.time() - cached.metadata.get("cached_at", 0) < self._CACHE_TTL_S:
                cached.is_cached = True
                return cached

        # 1. 意图路由
        router = self._get_router()
        if domain_name:
            _sir = get_service("search_intent_router")
            if _sir and "SearchDomain" in _sir:
                SearchDomain = _sir["SearchDomain"]
                DOMAIN_NAMES = _sir.get("DOMAIN_NAMES", {})
                try:
                    domain_enum = SearchDomain(domain_name)
                except ValueError:
                    domain_enum = SearchDomain.GENERAL
                route = router.route(query)
                route.primary_domain = domain_enum
                route.primary_name = DOMAIN_NAMES.get(domain_enum, "通用")
            else:
                route = router.route(query)
        else:
            route = router.route(query)

        # 2. 三级搜索
        hits: List[SearchHit] = []
        final_source = SourceLevel.NONE

        # Level 1: KnowledgeGraph
        kg_hits = self._search_kg(query, route.primary_domain)
        if kg_hits:
            hits = kg_hits
            final_source = SourceLevel.KG
            logger.debug("KG 命中: %s (%d hits)", query, len(kg_hits))

        # Level 2: AnySearch API
        if (not hits or len(hits) < max_hits) and self._api_enabled:
            api_hits = self._search_anysearch(query, route, max_hits)
            if api_hits:
                combined = hits + [h for h in api_hits if h not in hits]
                hits = combined[:max_hits]
                final_source = SourceLevel.ANYSEARCH

        # Level 3: DuckDuckGo
        if not hits or len(hits) < max(2, max_hits // 2):
            ddg_hits = self._search_ddg(query, route, max_hits)
            if ddg_hits:
                combined = hits + [h for h in ddg_hits if h not in hits]
                hits = combined[:max_hits]
                if final_source == SourceLevel.NONE:
                    final_source = SourceLevel.DUCKDUCKGO

        # 3. 跨域结果 (ambiguous query)
        cross_hits: List[SearchHit] = []
        if route.is_ambiguous and len(route.all_scores) >= 2:
            second_domain = route.all_scores[1][0]
            cross_hits = self._search_kg(
                query, second_domain, limit=2,
            )

        # 4. 构建结果
        answer = self._extract_answer(query, hits)
        summary = self._build_summary(hits)
        confidence = route.confidence * (0.9 if hits else 0.3)

        result = SmartSearchResult(
            query=query,
            domain=route.primary_domain.value,
            domain_name=route.primary_name,
            source_level=final_source,
            hits=hits,
            summary=summary,
            answer_snippet=answer,
            confidence=confidence,
            duration_ms=(time.time() - t0) * 1000,
            cross_domain_hits=cross_hits,
            metadata={
                "cached_at": time.time(),
                "route_confidence": route.confidence,
                "is_ambiguous": route.is_ambiguous,
            },
        )

        # 缓存
        self._add_to_cache(cache_key, result)

        return result

    def scenario_search(self, query: str,
                         scenario: str = "general",
                         max_hits: int = 5) -> SmartSearchResult:
        """场景化搜索 — 对标 AnySearch 5 场景评测

        scenarios: security / code / travel / competitive / health
        """
        scenario_domain_map = {
            "security": "security",
            "code": "developer",
            "travel": "travel",
            "competitive": "enterprise",
            "health": "health",
        }
        domain = scenario_domain_map.get(scenario, "general")
        return self.smart_search(query, domain_name=domain, max_hits=max_hits)

    def batch_search(self, queries: List[str],
                      domain: str = None,
                      max_workers: int = None) -> BatchSearchResult:
        """批量并行搜索 — 对标 AnySearch batch search"""
        t0 = time.time()

        if max_workers is None:
            max_workers = min(self._max_workers, len(queries))

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(self.smart_search, q, domain): q
                for q in queries[:5]
            }
            for future in futures.values():
                try:
                    results.append(future.result(timeout=30))
                except Exception as e:
                    logger.debug("batch_search 操作失败: %s", e)

        source_dist: Dict[str, int] = {}
        for r in results:
            source_dist[r.source_level] = source_dist.get(r.source_level, 0) + 1

        return BatchSearchResult(
            queries=queries, results=results,
            total_ms=(time.time() - t0) * 1000,
            source_distribution=source_dist,
        )

    # ═══════════════════════════════════════════════
    #  三级搜索实现
    # ═══════════════════════════════════════════════

    def _search_kg(self, query: str, domain,
                    limit: int = 5) -> List[SearchHit]:
        """Level 1: KnowledgeGraph 搜索"""
        if not self._kg_enabled or self._kg is None:
            return []

        try:
            kg_result = self._kg.query(query)
            if not kg_result or not isinstance(kg_result, dict):
                return []

            hits = []
            for item in kg_result.get("results", [])[:limit]:
                node_id = item.get("node_id", item.get("id", ""))
                hits.append(SearchHit(
                    title=str(node_id),
                    snippet=str(item)[:200],
                    source=SourceLevel.KG,
                    domain=domain.value if hasattr(domain, "value") else str(domain),
                    cached=True,
                ))

            return hits
        except Exception:
            return []

    def _search_anysearch(self, query: str,
                            route, max_hits: int = 5) -> List[SearchHit]:
        """Level 2: AnySearch API 搜索"""
        if not self._api_enabled or not self._api_key:
            return []

        try:
            url = f"{self._ANYSEARCH_API_BASE}/search"
            params = {
                "q": query,
                "domain": route.primary_domain.value,
                "max_results": min(max_hits, 5),
            }
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            }

            full_url = f"{url}?{urlencode(params)}"
            headers["Accept-Encoding"] = "gzip"  # gzip 压缩
            req = URLRequest(full_url, headers=headers)
            resp = urlopen(req, timeout=15)
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                import gzip
                raw = gzip.decompress(raw)
            data = json.loads(raw.decode())

            hits = []
            for item in data.get("results", [])[:2]:  # 从 max_hits 降至 2
                hits.append(SearchHit(
                    title=item.get("title", "")[:100],
                    url=item.get("url", ""),
                    snippet=item.get("snippet", item.get("content", ""))[:150],
                    score=item.get("score", 0.7),
                    source=SourceLevel.ANYSEARCH,
                    domain=route.primary_domain.value,
                ))

            return hits

        except URLError:
            logger.debug("AnySearch API 连接失败")
            return []
        except Exception:
            return []

    def _search_ddg(self, query: str,
                     route, max_hits: int = 5) -> List[SearchHit]:
        """Level 3: DuckDuckGo 兜底搜索"""
        if self._fetcher is None:
            try:
                self._get_fetcher()
            except Exception:
                return []

        if self._fetcher is None:
            return []

        try:
            results = self._fetcher.search(query, max_results=max_hits)
            if not results:
                return []

            hits = []
            if isinstance(results, list):
                for r in results[:max_hits]:
                    if isinstance(r, dict):
                        hits.append(SearchHit(
                            title=r.get("title", ""),
                            url=r.get("url", r.get("link", "")),
                            snippet=r.get("snippet", r.get("body", r.get("description", "")))[:300],
                            source=SourceLevel.DUCKDUCKGO,
                            domain=route.primary_domain.value,
                        ))
                    elif hasattr(r, "title"):
                        hits.append(SearchHit(
                            title=r.title,
                            url=getattr(r, "url", ""),
                            snippet=getattr(r, "snippet", "")[:300],
                            source=SourceLevel.DUCKDUCKGO,
                            domain=route.primary_domain.value,
                        ))

            return hits
        except Exception:
            return []

    # ═══════════════════════════════════════════════
    #  结果格式化
    # ═══════════════════════════════════════════════

    def _extract_answer(self, query: str,
                         hits: List[SearchHit]) -> str:
        """从命中中提取回答片段 — 对标 AnySearch 的 answer_snippet"""
        if not hits:
            return ""

        best = hits[0]
        if len(best.snippet) > 40:
            return best.snippet[:250]

        for h in hits[1:]:
            if len(h.snippet) > 60 and len(h.snippet) > len(best.snippet):
                return h.snippet[:250]

        return best.snippet[:250]

    def _build_summary(self, hits: List[SearchHit]) -> str:
        if not hits:
            return ""

        sources_used = set(h.source for h in hits)
        source_desc = "、".join(
            {"knowledge_graph": "本地知识图谱", "anysearch": "AnySearch API",
             "duckduckgo": "DuckDuckGo"}.get(s, s)
            for s in sources_used
        )

        return (
            f"从 {source_desc} 检索到 {len(hits)} 条相关结果。"
        )

    # ═══════════════════════════════════════════════
    #  缓存
    # ═══════════════════════════════════════════════

    def _add_to_cache(self, key: str, result: SmartSearchResult):
        self._cache[key] = result
        self._cache_queue.append(key)
        while len(self._cache_queue) > self._CACHE_MAX:
            old_key = self._cache_queue.popleft()
            self._cache.pop(old_key, None)

    def clear_cache(self):
        self._cache.clear()
        self._cache_queue.clear()

    # ═══════════════════════════════════════════════
    #  搜索引擎CLI (对标 AnySearch Skill 多运行时)
    # ═══════════════════════════════════════════════

    def cli_search(self, query: str, max_results: int = 5,
                    domain: str = None,
                    format: str = "markdown") -> str:
        """CLI 搜索接口 — 对标 AnySearch anysearch_cli

        Args:
            query: 搜索查询
            max_results: 最大结果数
            domain: 手动指定域
            format: 输出格式 ("markdown"/"json"/"text")

        Returns:
            格式化字符串
        """
        result = self.smart_search(query, domain_name=domain, max_hits=max_results)

        if format == "json":
            return json.dumps(result.to_dict(), indent=2, ensure_ascii=False)

        if format == "markdown":
            return result.to_markdown()

        # text 格式
        lines = [f"查询: {query} | 域: {result.domain_name} | "
                  f"来源: {result.source_level} | "
                  f"置信度: {result.confidence:.0%}"]
        for i, h in enumerate(result.hits[:max_results], 1):
            lines.append(f"{i}. {h.title}")
            lines.append(f"   {h.snippet[:200]}")
            lines.append(f"   {h.url}")
        return "\n".join(lines)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "search_count": self._search_count,
            "cache_size": len(self._cache),
            "cache_ttl_s": self._CACHE_TTL_S,
            "kg_enabled": self._kg_enabled,
            "api_enabled": self._api_enabled,
            "max_workers": self._max_workers,
        }


__all__ = [
    "AnySearchAdapter", "SmartSearchResult", "SearchHit",
    "BatchSearchResult", "SourceLevel",
]
