# -*- coding: utf-8 -*-
import time
import re
from typing import Dict, Optional, Any
import logging
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base import BaseModule


_logger = logging.getLogger(__name__)
class RealWebFetcher(BaseModule):
    """
    真实联网搜索器 — 多层回退机制 (YAML 驱动)

    配置来源: configs/services/web_gateway.yaml → backends 段
    路径注册: configs/common/runtime/system.yaml → paths.web_gateway

    优先级:
    1. DuckDuckGo (免费, 无需API密钥)
    2. Wikipedia API (结构化数据, 免费)
    3. 本地模拟 (开发/测试回退)
    """

    def __init__(self, max_results: int = None, timeout: float = None,
                 cache_ttl: float = 3600.0, max_cache_size: int = 200,
                 rate_limit_per_min: int = 10):
        super().__init__(name='RealWebFetcher')

        # 从 YAML 配置读取后端参数 (参考 camera/config.py 加载模式)
        backend_cfg = self._load_backend_config()
        bing_cfg = backend_cfg.get("bing", {})
        ddg_cfg = backend_cfg.get("duckduckgo", {})
        wiki_cfg = backend_cfg.get("wikipedia", {})
        trim_cfg = self._load_trim_config()

        self._bing_enabled = bing_cfg.get("enabled", True)
        self._bing_max_results = bing_cfg.get("max_results", 3)
        self.max_results = max_results if max_results is not None else ddg_cfg.get("max_results", 2)
        self.timeout = timeout if timeout is not None else ddg_cfg.get("timeout", 8.0)
        self.cache_ttl = cache_ttl
        self.max_cache_size = max_cache_size
        self.rate_limit_per_min = rate_limit_per_min
        self._cache: Dict[str, tuple] = {}
        self._request_timestamps: List[float] = []
        self._ddg_available = self._check_ddg()
        self._wikipedia_available = wiki_cfg.get("enabled", True)
        self._wiki_max_results = wiki_cfg.get("max_results", 2)
        self._wiki_summary_max_len = wiki_cfg.get("summary_max_len", 500)
        self._wiki_use_generator = wiki_cfg.get("use_generator", True)
        self._search_count = 0
        self._success_count = 0
        self._cache_hit_count = 0
        # 结果裁剪参数 (从 YAML 读取)
        self._max_summary_len = trim_cfg.get("max_summary_len", 500)
        self._max_snippets = trim_cfg.get("max_snippets", 2)
        self._max_snippet_len = trim_cfg.get("max_snippet_len", 150)
        self._max_urls = trim_cfg.get("max_urls", 3)
        # gzip 压缩
        self._use_gzip = backend_cfg.get("_gateway", {}).get("use_gzip", True)

    @staticmethod
    def _load_backend_config() -> Dict[str, Any]:
        """从 web_gateway.yaml 加载 backends 配置"""
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.gateway import load_gateway_config
            cfg = load_gateway_config()
            return cfg.get("backends", {})
        except Exception:
            return {}

    @staticmethod
    def _load_trim_config() -> Dict[str, Any]:
        """从 web_gateway.yaml 加载 result_trimming 配置"""
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.gateway import load_gateway_config
            cfg = load_gateway_config()
            return cfg.get("result_trimming", {})
        except Exception:
            return {}

    def fetch(self, query_text: str) -> Dict[str, Any]:
        self._search_count += 1
        now = time.time()

        query_norm = query_text.strip().lower()
        if query_norm in self._cache:
            cached_time, cached_result = self._cache[query_norm]
            if now - cached_time < self.cache_ttl:
                self._cache_hit_count += 1
                result = dict(cached_result)
                result["from_cache"] = True
                result["cached_at"] = cached_time
                return result
            else:
                del self._cache[query_norm]

        self._prune_old_requests(now)
        if len(self._request_timestamps) >= self.rate_limit_per_min:
            return {
                "urls": [],
                "summary": f"查询频率限制中，请稍后再试（每分钟最多{self.rate_limit_per_min}次）",
                "length": 0,
                "duration_ms": 0.0,
                "pub_time": now,
                "source": "rate_limited",
                "from_cache": False,
            }

        self._request_timestamps.append(now)

        # 优先级 0: Bing (国内可达, 零依赖) — 2026-08-02 联网不可用根因修复:
        #   DDG 缺库未装 / Wikipedia 境外域名 timeout → 全部回退失败
        result = self._try_bing(query_text)
        if result is not None and result.get("summary"):
            self._success_count += 1
            result["source"] = "bing"
            result["from_cache"] = False
            self._put_cache(query_norm, result)
            return result

        result = self._try_ddg(query_text)
        if result is not None and result.get("urls"):
            self._success_count += 1
            result["source"] = "duckduckgo"
            result["from_cache"] = False
            self._put_cache(query_norm, result)
            return result

        result = self._try_wikipedia(query_text)
        if result is not None and result.get("summary"):
            self._success_count += 1
            result["source"] = "wikipedia"
            result["from_cache"] = False
            self._put_cache(query_norm, result)
            return result

        empty_result = {
            "urls": [],
            "summary": f"未检索到相关信息（查询词: {query_text[:50]}）——联网搜索暂不可用，建议手动提供资料来源。",
            "length": 0,
            "duration_ms": 0.0,
            "pub_time": now,
            "source": "none",
            "from_cache": False,
        }
        self._put_cache(query_norm, empty_result)
        return empty_result

    def _put_cache(self, key: str, result: Dict[str, Any]):
        if len(self._cache) >= self.max_cache_size:
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][0])
            del self._cache[oldest_key]
        self._cache[key] = (time.time(), dict(result))

    def _prune_old_requests(self, now: float):
        cutoff = now - 60.0
        self._request_timestamps = [t for t in self._request_timestamps if t > cutoff]

    def _check_ddg(self) -> bool:
        try:
            from ddgs import DDGS
            return True
        except ImportError as e:
            _logger.debug("_check_ddg 操作失败: %s", e)
        try:
            from duckduckgo_search import DDGS
            return True
        except ImportError:
            self.logger.info("DuckDuckGo 搜索不可用, 回退到 Wikipedia")
            return False

    def _try_bing(self, query_text: str) -> Optional[Dict[str, Any]]:
        """优先级 0: 必应搜索（国内可达，零依赖，RSS XML 解析）

        背景（2026-08-02 联网不可用根因修复）：
          DDG 依赖库未装 + Wikipedia 境外域名 timeout → 后端全链降级。
          实测必应（www.bing.com）国内可达且有真实中文结果，故置最高优先级。

        实现：走 format=rss（XML 2.0 结构化输出，比 HTML 正则稳定——
        实测 Bing HTML 布局每次请求有 A/B 变体，正则不可靠；
        RSS 恒定 item/title/link/description，且响应小（~6KB）省流量）。
        """
        if not self._bing_enabled:
            return None
        try:
            import urllib.request
            import urllib.parse
            import html as html_module
            import xml.etree.ElementTree as ET
            url = ("https://www.bing.com/search?format=rss&count=%d&q=%s"
                   % (self._bing_max_results + 2,
                      urllib.parse.quote(query_text)))
            req = urllib.request.Request(url, headers={
                "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                               "AppleWebKit/537.36 (KHTML, like Gecko) "
                               "Chrome/120.0 Safari/537.36"),
                "Accept-Language": "zh-CN,zh;q=0.9",
            })
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
            root = ET.fromstring(raw)
            items = root.findall(".//item")
            if not items:
                return None
            urls: list = []
            snippets: list = []
            summary_parts: list = []
            for it in items[:self._bing_max_results]:
                title = (it.findtext("title") or "").strip()
                link = (it.findtext("link") or "").strip()
                desc = (it.findtext("description") or "").strip()
                # 摘要去 HTML 标签 + 归一化空白
                snip = html_module.unescape(
                    re.sub(r"<[^>]+>", "", desc))
                snip = re.sub(r"\s+", " ", snip).strip()[
                    :self._max_snippet_len]
                if not title or not link:
                    continue
                urls.append(link)
                snippets.append(f"{title}：{snip}" if snip else title)
                if snip:
                    summary_parts.append(f"{title}：{snip}")
            if not urls:
                return None
            return {
                "urls": urls[:self._max_urls],
                "snippets": snippets[:self._max_snippets],
                "summary": (summary_parts[0] if summary_parts
                            else snippets[0])[:self._max_summary_len],
                "length": len(summary_parts[0] if summary_parts
                              else snippets[0]),
                "duration_ms": 200.0,
                "pub_time": time.time(),
            }
        except Exception as e:
            self.logger.debug("Bing 查询失败: %s", e)
            return None

    def _try_ddg(self, query_text: str) -> Optional[Dict[str, Any]]:
        DDGS = None
        try:
            from ddgs import DDGS
        except ImportError as e:
            _logger.debug("_try_ddg 操作失败: %s", e)
        if DDGS is None:
            try:
                from duckduckgo_search import DDGS
            except ImportError:
                return None

        if DDGS is None:
            return None

        try:
            ddgs = DDGS()
            results = list(ddgs.text(query_text, max_results=self.max_results))

            if not results:
                return None

            # 只保留 URL 和摘要, 裁剪到最小 (参数从 YAML 读取)
            urls = [r.get("href", r.get("link", "")) for r in results[:self.max_results] if r.get("href") or r.get("link")]
            snippets = [r.get("body", r.get("snippet", ""))[:self._max_snippet_len] for r in results[:self._max_snippets]]
            combined = " ".join(s.get("body", "")[:self._max_summary_len] for s in results[:self._max_snippets] if isinstance(s, dict) and s.get("body"))
            combined = combined[:self._max_summary_len] if combined else ""

            return {
                "urls": urls[:self._max_urls],
                "snippets": snippets,
                "summary": combined or " ".join(snippets[:self._max_snippets]),
                "length": len(combined),
                "duration_ms": 200.0,
                "pub_time": time.time(),
            }
        except Exception as e:
            self.logger.debug("DuckDuckGo 查询失败: %s", e)
            return None

    def _try_wikipedia(self, query_text: str) -> Optional[Dict[str, Any]]:
        try:
            import urllib.request
            import urllib.parse
            import json
            import gzip as gzip_module

            # 一次请求同时获取搜索结果 + 摘要 (使用 generator 减少请求次数)
            params = urllib.parse.urlencode({
                "action": "query",
                "generator": "search",
                "gsrsearch": query_text,
                "gsrlimit": self._wiki_max_results,
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "exlimit": self._wiki_max_results,
                "format": "json",
            })
            url = f"https://zh.wikipedia.org/w/api.php?{params}"
            headers = {
                "User-Agent": "TiandaoSystem/1.0",
                "Accept-Encoding": "gzip",     # gzip 压缩, 减少流量
            }
            req = urllib.request.Request(url, headers=headers)

            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_data = resp.read()
                # 处理 gzip 响应
                if resp.headers.get("Content-Encoding") == "gzip":
                    raw_data = gzip_module.decompress(raw_data)
                data = json.loads(raw_data.decode("utf-8"))

            pages = data.get("query", {}).get("pages", {})
            if not pages:
                return None

            # 按 index 排序
            sorted_pages = sorted(pages.values(), key=lambda p: p.get("index", 999))
            titles = [p.get("title", "") for p in sorted_pages[:2]]
            snippets = [re.sub(r'<[^>]+>', '', p.get("snippet", ""))[:150] for p in sorted_pages[:2]]

            # 直接从 generator 结果中获取摘要, 不再单独请求
            summary = ""
            for p in sorted_pages[:1]:
                extract = p.get("extract", "")
                if extract:
                    summary = extract[:self._wiki_summary_max_len]
                    break

            if not summary:
                summary = " ".join(snippets[:self._max_snippets])[:self._max_summary_len]

            return {
                "urls": [f"https://zh.wikipedia.org/wiki/{urllib.parse.quote(t)}" for t in titles[:2]],
                "snippets": snippets[:2],
                "summary": summary,
                "length": len(summary),
                "duration_ms": 300.0,
                "pub_time": time.time(),
            }

        except Exception as e:
            self.logger.debug("Wikipedia 查询失败: %s", e)
            return None

    def _fetch_wikipedia_summary(self, title: str) -> Optional[str]:
        try:
            import urllib.request
            import urllib.parse
            import json

            params = urllib.parse.urlencode({
                "action": "query",
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "titles": title,
                "format": "json",
            })
            url = f"https://zh.wikipedia.org/w/api.php?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "TiandaoSystem/1.0"})

            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            pages = data.get("query", {}).get("pages", {})
            for pid, page in pages.items():
                extract = page.get("extract", "")
                if extract:
                    return extract[:2000]
            return None
        except Exception:
            import traceback; import logging
            get_logger("webfetch").debug('返回None: %s', traceback.format_exc()[-120:])
            return None

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_searches": self._search_count,
            "successful": self._success_count,
            "cache_hits": self._cache_hit_count,
            "cache_size": len(self._cache),
            "success_rate": (
                self._success_count / max(self._search_count - self._cache_hit_count, 1)
            ),
            "cache_hit_rate": (
                self._cache_hit_count / max(self._search_count, 1)
            ),
            "ddg_available": self._ddg_available,
        }


__all__ = ["RealWebFetcher"]
