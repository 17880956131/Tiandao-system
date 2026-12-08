# -*- coding: utf-8 -*-
"""
P123 轻量级网页获取器 - ZeroDependencyWebFetcher

不依赖任何搜索API库，直接用requests发HTTP请求。
默认使用Wikipedia API（免费、无需密钥、返回结构化JSON）。

使用方式：

    from common.L4_0_engines.cognitive.zero_dep_web_fetcher import ZeroDepWebFetcher

    fetcher = ZeroDepWebFetcher()
    results = fetcher.search("深度学习")
    for r in results:
        print(r['title'], r['content'][:50])
"""
from __future__ import annotations

import requests
import time
import logging
from typing import Dict, List, Optional, Any
from urllib.parse import quote

logger = logging.getLogger("ZeroDepWebFetcher")


class ZeroDepWebFetcher:
    """零依赖网页获取器

    直接用requests访问免费API，不装任何搜索库。
    支持：Wikipedia API、通用网页抓取（降级）
    """

    def __init__(self,
                 timeout: float = 10.0,
                 max_results: int = 5,
                 language: str = "zh",
                 user_agent: str = "TiandaoSystem/1.0 (AutonomousLearner)",
                 # 系统侧限流配置
                 daily_budget_bytes: int = 5 * 1024 * 1024 * 1024,
                 max_queries_per_minute: int = 20,
                 max_queries_per_hour: int = 200,
                 cache_ttl: float = 3600.0):
        self.timeout = timeout
        self.max_results = max_results
        self.language = language
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': user_agent,
            'Accept': 'application/json',
        })

        # 系统侧限流配置
        self.daily_budget_bytes = daily_budget_bytes
        self.max_queries_per_minute = max_queries_per_minute
        self.max_queries_per_hour = max_queries_per_hour

        # 限流状态
        self._request_timestamps: List[float] = []
        self._daily_bytes_used: int = 0
        self._daily_reset_time: float = time.time()

        # 统计
        self._stats = {
            'total_queries': 0,
            'success': 0,
            'failed': 0,
            'cache_hits': 0,
            'rate_limited': 0,
            'budget_exceeded': 0,
            'bytes_sent': 0,
            'bytes_received': 0,
        }
        self._cache: Dict[str, List[Dict[str, Any]]] = {}
        self._cache_ttl = cache_ttl
        self._cache_time: Dict[str, float] = {}

    def _record_traffic(self, response: requests.Response):
        """记录请求流量"""
        # 请求大小（估算）
        request_size = len(response.request.body or b'')
        request_size += len(str(response.request.headers))
        self._stats['bytes_sent'] += request_size

        # 响应大小
        response_size = len(response.content)
        response_size += len(str(response.headers))
        self._stats['bytes_received'] += response_size

        # 更新每日流量使用
        self._daily_bytes_used += request_size + response_size

    def _check_rate_limit(self):
        """系统侧限流检查"""
        now = time.time()

        # 每日预算重置
        if now - self._daily_reset_time > 86400:
            self._daily_bytes_used = 0
            self._daily_reset_time = now

        # 每日流量预算检查
        if self._daily_bytes_used >= self.daily_budget_bytes:
            self._stats['budget_exceeded'] += 1
            used_gb = self._daily_bytes_used / (1024**3)
            return False, f"每日流量预算已用完 ({used_gb:.2f}GB)"

        # 清理过期时间戳
        self._request_timestamps = [t for t in self._request_timestamps if now - t < 3600]

        # 每分钟请求数
        last_minute = len([t for t in self._request_timestamps if now - t < 60])
        if last_minute >= self.max_queries_per_minute:
            self._stats['rate_limited'] += 1
            return False, f"每分钟请求数已达上限 ({self.max_queries_per_minute})"

        # 每小时请求数
        last_hour = len(self._request_timestamps)
        if last_hour >= self.max_queries_per_hour:
            self._stats['rate_limited'] += 1
            return False, f"每小时请求数已达上限 ({self.max_queries_per_hour})"

        return True, "允许"

    def get_traffic_status(self):
        """获取系统侧流量状态"""
        now = time.time()
        last_minute = len([t for t in self._request_timestamps if now - t < 60])
        last_hour = len([t for t in self._request_timestamps if now - t < 3600])
        used_gb = self._daily_bytes_used / (1024**3)
        budget_gb = self.daily_budget_bytes / (1024**3)
        return {
            'daily_used_gb': round(used_gb, 4),
            'daily_budget_gb': round(budget_gb, 2),
            'daily_remaining_gb': round(budget_gb - used_gb, 4),
            'usage_percent': round(used_gb / budget_gb * 100, 2) if budget_gb > 0 else 0,
            'queries_last_minute': last_minute,
            'queries_last_hour': last_hour,
            'max_per_minute': self.max_queries_per_minute,
            'max_per_hour': self.max_queries_per_hour,
            'rate_limited_count': self._stats.get('rate_limited', 0),
            'budget_exceeded_count': self._stats.get('budget_exceeded', 0),
            'total_bytes_sent': self._stats.get('bytes_sent', 0),
            'total_bytes_received': self._stats.get('bytes_received', 0),
        }

    def _get(self, url: str, **kwargs) -> requests.Response:
        """包装GET请求，自动记录流量"""
        response = self._get(url, timeout=self.timeout, **kwargs)
        return response

    def search(self, query: str) -> List[Dict[str, Any]]:
        """搜索关键词，返回结构化结果

        优先用必应搜索HTML（国内可直接访问），
        失败则降级到Wikipedia（需要代理环境）。
        """
        # 系统侧限流检查
        allowed, reason = self._check_rate_limit()
        if not allowed:
            logger.warning(f"系统侧限流拦截: {reason}")
            return []

        self._stats['total_queries'] += 1
        self._request_timestamps.append(time.time())

        # 检查缓存
        cache_key = query.lower().strip()
        if cache_key in self._cache:
            if time.time() - self._cache_time.get(cache_key, 0) < self._cache_ttl:
                self._stats['cache_hits'] += 1
                return self._cache[cache_key]

        # 优先用必应搜索HTML（国内可访问）
        results = self._search_bing_html(query)

        if not results:
            # 必应失败，尝试Wikipedia（需要代理）
            logger.warning(f"必应搜索失败，尝试Wikipedia: {query}")
            results = self._search_wikipedia(query)

        if results:
            self._stats['success'] += 1
            self._cache[cache_key] = results
            self._cache_time[cache_key] = time.time()
        else:
            self._stats['failed'] += 1
            logger.error(f"所有搜索方式失败: {query}")

        return results

    def _search_bing_html(self, query: str) -> List[Dict[str, Any]]:
        """用必应搜索HTML结果页（国内可直接访问）

        直接请求必应搜索结果页，解析标题、URL和摘要。
        不需要API密钥，零额外依赖。
        """
        import re
        try:
            url = f"https://www.bing.com/search?q={quote(query)}&count={self.max_results}"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml',
                'Accept-Language': 'zh-CN,zh;q=0.9',
            }

            response = self._get(url, headers=headers)
            html = response.text

            results = []

            # 方式1：提取所有h2中的链接（搜索结果标题）
            h2_links = re.findall(
                r'<h2[^>]*><a[^>]*href="([^"]*)"[^>]*>(.*?)</a></h2>',
                html, re.DOTALL
            )

            for link, title_html in h2_links[:self.max_results]:
                title = self._clean_html(title_html)
                if not title or len(title) < 3:
                    continue

                # 清理URL
                if link.startswith('/'):
                    link = 'https://www.bing.com' + link

                # 在标题附近找摘要（b_caption中的p标签）
                # 简化：用标题位置找后续的p标签
                snippet = self._find_snippet_near(html, title_html)

                results.append({
                    'title': title,
                    'content': snippet if snippet else title,
                    'url': link,
                    'source': 'bing_html',
                })

            # 方式2：如果h2提取失败，用通用链接提取
            if not results:
                all_links = re.findall(
                    r'<a[^>]*href="(http[^"]*)"[^>]*>(.*?)</a>',
                    html, re.DOTALL
                )
                seen_urls = set()
                for link, title_html in all_links:
                    title = self._clean_html(title_html)
                    if (not title or len(title) < 8
                            or 'bing.com' in link
                            or 'microsoft.com' in link
                            or link in seen_urls):
                        continue
                    seen_urls.add(link)
                    results.append({
                        'title': title,
                        'content': title,
                        'url': link,
                        'source': 'bing_html',
                    })
                    if len(results) >= self.max_results:
                        break

            logger.info(f"必应搜索 '{query}' 返回 {len(results)} 条结果")
            return results

        except requests.exceptions.RequestException as e:
            logger.warning(f"必应请求失败: {e}")
            return []
        except Exception as e:
            logger.warning(f"必应解析失败: {e}")
            return []

    @staticmethod
    def _find_snippet_near(html: str, title_html: str, max_search: int = 2000) -> str:
        """在标题附近找摘要文本"""
        import re
        try:
            idx = html.find(title_html)
            if idx < 0:
                return ''
            # 在标题后max_search字符范围内找p标签内容
            region = html[idx:idx + max_search]
            p_matches = re.findall(r'<p[^>]*>(.*?)</p>', region, re.DOTALL)
            for p in p_matches:
                clean = re.sub(r'<[^>]+>', '', p).strip()
                if len(clean) > 20:
                    return clean[:300]
        except Exception as e:
            logger.warning("_find_snippet_near 执行失败: %s", e)
        return ''

    def _search_wikipedia(self, query: str) -> List[Dict[str, Any]]:
        """用Wikipedia API搜索

        API文档: https://www.mediawiki.org/wiki/API:Search
        """
        try:
            url = f"https://{self.language}.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'list': 'search',
                'srsearch': query,
                'srlimit': self.max_results,
                'format': 'json',
                'utf8': 1,
            }

            response = self._get(url, params=params)
            response.raise_for_status()
            data = response.json()

            search_results = data.get('query', {}).get('search', [])
            if not search_results:
                return []

            results = []
            for item in search_results[:self.max_results]:
                title = item.get('title', '')
                pageid = item.get('pageid', '')
                snippet = item.get('snippet', '')

                # 清理HTML标签
                clean_snippet = self._clean_html(snippet)

                # 获取页面摘要（可选，增加内容量）
                content = self._get_wikipedia_summary(pageid) if pageid else clean_snippet
                if not content:
                    content = clean_snippet

                results.append({
                    'title': title,
                    'content': content,
                    'url': f"https://{self.language}.wikipedia.org/wiki/{quote(title)}",
                    'source': 'wikipedia',
                    'pageid': pageid,
                })

            logger.info(f"Wikipedia搜索 '{query}' 返回 {len(results)} 条结果")
            return results

        except requests.exceptions.RequestException as e:
            logger.warning(f"Wikipedia请求失败: {e}")
            return []
        except Exception as e:
            logger.warning(f"Wikipedia解析失败: {e}")
            return []

    def _get_wikipedia_summary(self, pageid: str) -> str:
        """获取Wikipedia页面摘要

        使用extracts API返回纯文本摘要。
        """
        try:
            url = f"https://{self.language}.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'pageids': pageid,
                'prop': 'extracts',
                'exintro': 1,
                'explaintext': 1,
                'format': 'json',
            }

            response = self._get(url, params=params)
            response.raise_for_status()
            data = response.json()

            pages = data.get('query', {}).get('pages', {})
            page = pages.get(str(pageid), {})
            extract = page.get('extract', '')

            # 限制长度，避免太长
            if len(extract) > 1000:
                extract = extract[:1000] + '...'

            return extract.strip()

        except Exception as e:
            logger.debug(f"获取摘要失败: {e}")
            return ''

    def _search_generic(self, query: str) -> List[Dict[str, Any]]:
        """通用网页抓取（降级方案）

        直接请求搜索引擎结果页，解析标题和摘要。
        注意：可能有反爬限制，作为降级使用。
        """
        try:
            # 用DuckDuckGo的HTML版本（不需要API库）
            url = f"https://html.duckduckgo.com/html/?q={quote(query)}"
            response = self._get(url)
            response.raise_for_status()

            # 简单解析HTML结果
            results = self._parse_ddg_html(response.text)
            return results[:self.max_results]

        except Exception as e:
            logger.warning(f"通用抓取失败: {e}")
            return []

    @staticmethod
    def _parse_ddg_html(html: str) -> List[Dict[str, Any]]:
        """简单解析DuckDuckGo HTML结果页"""
        import re
        results = []

        # 匹配结果块
        pattern = r'<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>'
        matches = re.findall(pattern, html, re.DOTALL)

        for url, title in matches[:5]:
            clean_title = re.sub(r'<[^>]+>', '', title).strip()
            # 清理URL
            if 'uddg=' in url:
                from urllib.parse import unquote
                url = unquote(url.split('uddg=')[1].split('&')[0])

            results.append({
                'title': clean_title,
                'content': clean_title,  # HTML版没有摘要，用标题代替
                'url': url,
                'source': 'duckduckgo_html',
            })

        return results

    @staticmethod
    def _clean_html(text: str) -> str:
        """清理HTML标签"""
        import re
        # 移除标签
        clean = re.sub(r'<[^>]+>', '', text)
        # 移除多余空白
        clean = re.sub(r'\s+', ' ', clean).strip()
        return clean

    def fetch_page(self, url: str, max_length: int = 2000) -> str:
        """抓取单个网页的纯文本内容

        Args:
            url: 网页URL
            max_length: 最大返回长度

        Returns:
            网页纯文本内容
        """
        try:
            response = self._get(url)
            response.raise_for_status()

            # 简单的HTML转纯文本
            text = self._html_to_text(response.text)

            if len(text) > max_length:
                text = text[:max_length] + '...'

            return text

        except Exception as e:
            logger.warning(f"抓取网页失败 {url}: {e}")
            return ''

    @staticmethod
    def _html_to_text(html: str) -> str:
        """简单HTML转纯文本"""
        import re
        # 移除script和style
        text = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL)
        text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
        # 移除标签
        text = re.sub(r'<[^>]+>', ' ', text)
        # 清理空白
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            'cache_size': len(self._cache),
            'success_rate': (
                self._stats['success'] / max(self._stats['total_queries'], 1)
            ),
        }

    def close(self):
        """关闭会话"""
        self.session.close()
