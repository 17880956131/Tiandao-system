# -*- coding: utf-8 -*-
"""
零API密钥采集引擎 — 对标 Agent-Reach 的无密钥设计
=====================================================

对标 Panniantong/Agent-Reach (30.8K⭐, MIT):

  Agent-Reach 的零成本哲学:
    "所有工具开源、所有 API 免费。绕开官方 API，直接解析网页内容。"

  Tiandao 增强:
    1. Jina Reader 集成   — 对标 Agent-Reach web.py (零配置网页阅读)
    2. Cookie 认证管理      — 对标 Agent-Reach Cookie-Editor 流程
    3. HTML → Markdown 清洗 — 对标 Agent-Reach 的净化输出
    4. 多引擎 fallback     — Jina Reader → 原生请求 → DataPurifier

  对标 Agent-Reach 选型:
    Jina Reader (9.8K Star, 免费, 无 API Key)
    yt-dlp (154K Star, YouTube + B站 + 1800站)
    rdt-cli (304 Star, Reddit Cookie)
    twitter-cli (2.1K Star, Twitter Cookie)

  Cookie 安全 — 对标 Agent-Reach:
    "Cookie 只存在你本地，不上传不外传。代码完全开源。"

用法:
  engine = WebScraperEngine()
  engine.set_cookie("twitter", cookie_json_path)
  md = engine.scrape("https://example.com")  # → Markdown
  html = engine.scrape_raw("https://example.com")  # → 原始HTML
"""


from __future__ import annotations

from common.L3_0_base import BaseModule
import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import Request as URLRequest
from urllib.request import urlopen
from urllib.parse import quote_plus

import numpy as np

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  Cookie 管理 — 对标 Agent-Reach Cookie-Editor
# ═══════════════════════════════════════════════

@dataclass
class CookieStore:
    """Cookie 存储 — 对标 Agent-Reach ~/.agent-reach/config.yaml"""
    platform: str = ""
    cookies: List[Dict] = field(default_factory=list)
    file_path: str = ""
    loaded_at: float = 0.0
    expires_at: float = float("inf")

    def to_header(self) -> str:
        parts = []
        for c in self.cookies:
            name = c.get("name", c.get("Name", ""))
            value = c.get("value", c.get("Value", ""))
            if name and value:
                parts.append(f"{name}={value}")
        return "; ".join(parts)

    def is_valid(self) -> bool:
        return len(self.cookies) > 0 and time.time() < self.expires_at


class CookieManager(BaseModule):
    """Cookie 管理器 — 对标 Agent-Reach Cookie 管理

    对标流程:
      浏览器登录 → Cookie-Editor 导出 JSON → 保存到本地 → 引擎使用
    """

    def __init__(self, base_dir: str = "~/.tiandao/cookies"):
        self._base_dir = Path(base_dir).expanduser()
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._stores: Dict[str, CookieStore] = {}
        self._load_all()

    def set_cookie(self, platform: str,
                    cookie_json_or_path: str) -> CookieStore:
        """导入 Cookie — 对标 Cookie-Editor 导出格式

        Args:
            platform: 平台名 (twitter/reddit/github/bilibili/xiaohongshu)
            cookie_json_or_path: Cookie JSON 字符串 或 文件路径
        """
        cookies = []

        path = Path(cookie_json_or_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cookies = data if isinstance(data, list) else []
        else:
            try:
                data = json.loads(cookie_json_or_path)
                cookies = data if isinstance(data, list) else []
            except json.JSONDecodeError as e:
                logger.debug("set_cookie 执行失败: %s", e)
                cookies = [{"name": platform, "value": cookie_json_or_path}]

        store = CookieStore(
            platform=platform, cookies=cookies,
            file_path=str(path) if path.exists() else "",
            loaded_at=time.time(),
        )
        self._stores[platform] = store
        self._save_store(platform, store)
        return store

    def get_cookie(self, platform: str) -> Optional[CookieStore]:
        store = self._stores.get(platform)
        if store and store.is_valid():
            return store
        return None

    def remove_cookie(self, platform: str) -> bool:
        if platform in self._stores:
            del self._stores[platform]
            store_path = self._base_dir / f"{platform}.json"
            if store_path.exists():
                store_path.unlink()
            return True
        return False

    def _save_store(self, platform: str, store: CookieStore):
        path = self._base_dir / f"{platform}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "platform": platform,
                "cookies": store.cookies,
                "loaded_at": store.loaded_at,
            }, f, indent=2)

    def _load_all(self):
        for json_file in self._base_dir.glob("*.json"):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                platform = data.get("platform", json_file.stem)
                self._stores[platform] = CookieStore(
                    platform=platform,
                    cookies=data.get("cookies", []),
                    file_path=str(json_file),
                    loaded_at=data.get("loaded_at", 0),
                )
            except Exception as e:
                logger.warning("_load_all 执行失败: %s", e)

    def list_platforms(self) -> List[str]:
        return list(self._stores.keys())

    def get_statistics(self) -> Dict:
        return {
            "n_platforms": len(self._stores),
            "platforms": self.list_platforms(),
            "base_dir": str(self._base_dir),
        }


# ═══════════════════════════════════════════════
#  HTML → Markdown 清洗器
# ═══════════════════════════════════════════════

class HTMLToMarkdown(BaseModule):
    """HTML → Markdown 清洗器 — 对标 Agent-Reach 净化输出

    对标 Agent-Reach 的 "抓回来一堆 HTML 标签，根本没法读" 问题的解决方案。
    """

    _SKIP_TAGS = {"script", "style", "nav", "footer", "header",
                   "aside", "noscript", "iframe", "svg", "form"}

    def convert(self, html: str, title: str = "") -> str:
        """HTML → 干净 Markdown

        Args:
            html: 原始 HTML
            title: 可选标题

        Returns:
            干净的 Markdown 文本
        """
        text = html

        # 1. 移除不可见标签内容
        for tag in self._SKIP_TAGS:
            text = re.sub(
                rf"<{tag}[^>]*>.*?</{tag}>", "", text,
                flags=re.DOTALL | re.IGNORECASE,
            )

        # 2. 提取标题
        if not title:
            title_match = re.search(r"<title[^>]*>(.*?)</title>", text, re.IGNORECASE)
            if title_match:
                title = title_match.group(1).strip()

        # 3. 转换标签
        text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
        text = re.sub(r"</p>", "\n\n", text, flags=re.IGNORECASE)
        text = re.sub(r"</div>", "\n", text, flags=re.IGNORECASE)
        text = re.sub(r"</li>", "\n", text, flags=re.IGNORECASE)

        # 4. 转换标题
        for level in range(1, 7):
            text = re.sub(
                rf"<h{level}[^>]*>(.*?)</h{level}>",
                lambda m, lvl=level: f"\n\n{'#' * lvl} {m.group(1).strip()}\n\n",
                text, flags=re.DOTALL | re.IGNORECASE,
            )

        # 5. 转换链接
        text = re.sub(
            r'<a[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
            r'[\2](\1)', text, flags=re.DOTALL | re.IGNORECASE,
        )

        # 6. 转换粗体/斜体
        text = re.sub(r"<(?:strong|b)[^>]*>(.*?)</(?:strong|b)>",
                       r"**\1**", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<(?:em|i)[^>]*>(.*?)</(?:em|i)>",
                       r"*\1*", text, flags=re.DOTALL | re.IGNORECASE)

        # 7. 转换列表
        text = re.sub(r"<li[^>]*>(.*?)</li>",
                       r"- \1", text, flags=re.DOTALL | re.IGNORECASE)

        # 8. 转换代码块
        text = re.sub(r"<code[^>]*>(.*?)</code>",
                       r"`\1`", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<pre[^>]*>(.*?)</pre>",
                       r"\n```\n\1\n```\n", text, flags=re.DOTALL | re.IGNORECASE)

        # 9. 移除所有剩余 HTML 标签
        text = re.sub(r"<[^>]+>", " ", text)

        # 10. HTML 实体解码
        entities = {
            "&amp;": "&", "&lt;": "<", "&gt;": ">",
            "&quot;": '"', "&#39;": "'", "&nbsp;": " ",
            "&mdash;": "—", "&ndash;": "–", "&hellip;": "…",
            "&laquo;": "«", "&raquo;": "»",
        }
        for entity, replacement in entities.items():
            text = text.replace(entity, replacement)
        text = re.sub(r"&#(\d+);", lambda m: chr(int(m.group(1))), text)
        text = re.sub(r"&#x([0-9a-fA-F]+);",
                       lambda m: chr(int(m.group(1), 16)), text)

        # 11. 空白清洗
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)

        # 12. 添加标题
        if title:
            text = f"# {title}\n\n{text}"

        return text.strip()

    def extract_links(self, html: str) -> List[Dict[str, str]]:
        """提取所有链接"""
        links = re.findall(
            r'<a[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
            html, re.DOTALL | re.IGNORECASE,
        )
        return [{"url": url, "text": re.sub(r"<[^>]+>", "", text).strip()}
                for url, text in links]

    def extract_main_content(self, html: str) -> str:
        """提取主体内容 (移除导航/侧栏/页脚)"""
        # 尝试常见内容区域
        content_patterns = [
            r"<article[^>]*>(.*?)</article>",
            r"<main[^>]*>(.*?)</main>",
            r'<div[^>]*class=["\'][^"\']*(?:content|post|article|entry)[^"\']*["\'][^>]*>(.*?)</div>',
        ]
        for pattern in content_patterns:
            m = re.search(pattern, html, re.DOTALL | re.IGNORECASE)
            if m:
                return m.group(1)
        return html


# ═══════════════════════════════════════════════
#  WebScraperEngine
# ═══════════════════════════════════════════════

class WebScraperEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。WebScraperEngine是零API密钥采集引擎，对标Agent-Reach无密钥设计。文件较大(303行)，建议后续拆分爬取策略。)

    零API密钥采集引擎 — 对标 Agent-Reach 的无密钥设计

    三级策略:
      1. Jina Reader (免费, 无密钥, Markdown 输出)
      2. 原生 urllib + Cookie (直接请求, Cookie 认证)
      3. DataPurifier 清洗 (HTML → 文本回退)

    对标 Agent-Reach:
      "所有工具开源、所有 API 免费。
       绕开官方 API，直接解析网页内容。"
    """

    _JINA_READER = "https://r.jina.ai"
    _USER_AGENTS = [
        "Mozilla/5.0 (compatible; Tiandao/2.1; +https://tiandao.ai)",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    ]

    def __init__(self, cookie_manager: CookieManager = None,
                  use_jina: bool = True,
                  timeout: float = 15.0,
                  max_retries: int = 2):
        self._cookies = cookie_manager or CookieManager()
        self.use_jina = use_jina
        self._timeout = timeout
        self._max_retries = max_retries
        self._html_cleaner = HTMLToMarkdown()
        self._scrape_count = 0
        self._cache: Dict[str, str] = {}
        self._cache_queue: deque = deque(maxlen=200)

    def scrape(self, url: str, platform: str = "web",
                use_cache: bool = True) -> Dict[str, Any]:
        """采集网页 → Markdown — 对标 Agent-Reach web.py

        Args:
            url: 目标 URL
            platform: 平台名 (用于 Cookie 选择)
            use_cache: 是否使用缓存

        Returns:
            {url, title, content_md, content_length, source, elapsed_ms}
        """
        self._scrape_count += 1
        t0 = time.time()

        cache_key = f"{platform}:{url}"
        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            return {"url": url, "title": "", "content_md": cached,
                    "content_length": len(cached), "source": "cache",
                    "elapsed_ms": (time.time() - t0) * 1000}

        content_md = ""
        source = "none"

        # Level 1: Jina Reader (零配置, Markdown 输出)
        if self.use_jina:
            content_md = self._try_jina(url)
            if content_md:
                source = "jina_reader"

        # Level 2: 原生请求 + Cookie
        if not content_md:
            html = self._try_raw(url, platform)
            if html:
                content_md = self._html_cleaner.convert(html)
                source = "raw_html"

        # Level 3: Simple text extraction
        if not content_md:
            html = self._try_raw(url, platform)
            if html:
                content_md = re.sub(r"<[^>]+>", " ", html)
                content_md = re.sub(r"\s+", " ", content_md)
                source = "raw_text"

        # Cache
        if content_md and use_cache:
            self._cache[cache_key] = content_md
            self._cache_queue.append(cache_key)

        # Extract title
        title = ""
        if content_md:
            title_match = re.search(r"^# (.+)$", content_md, re.MULTILINE)
            if title_match:
                title = title_match.group(1)
            else:
                for line in content_md.split("\n")[:5]:
                    if line.strip() and not line.startswith("http"):
                        title = line[:100]
                        break

        return {
            "url": url,
            "title": title,
            "content_md": content_md,
            "content_length": len(content_md),
            "source": source,
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "platform": platform,
        }

    def scrape_batch(self, urls: List[str], platform: str = "web",
                      max_workers: int = 3) -> List[Dict]:
        """批量采集"""
        import concurrent.futures
        results = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(max_workers, len(urls)),
        ) as pool:
            futures = {pool.submit(self.scrape, u, platform): i for i, u in enumerate(urls)}
            for future in concurrent.futures.as_completed(futures):
                try:
                    results.append(future.result(timeout=30))
                except Exception as e:
                    logger.warning("scrape_batch 执行失败: %s", e)
        return results

    def scrape_raw(self, url: str, platform: str = "web") -> Optional[str]:
        """采集原始 HTML (不转换)"""
        html = self._try_raw(url, platform)
        return html

    def extract_links(self, url: str) -> List[Dict[str, str]]:
        """提取页面所有链接"""
        html = self._try_raw(url, "web")
        if html:
            return self._html_cleaner.extract_links(html)
        return []

    def check_availability(self, url: str = "https://httpbin.org/ip") -> Dict:
        """检查网络可用性"""
        t0 = time.time()
        result = {"jina_available": False, "raw_available": False}

        try:
            req = URLRequest(f"{self._JINA_READER}/{url}")
            resp = urlopen(req, timeout=10)
            result["jina_available"] = resp.status == 200
        except Exception as e:
            logger.warning("check_availability 执行失败: %s", e)

        try:
            req = URLRequest(url, headers={"User-Agent": self._USER_AGENTS[0]})
            resp = urlopen(req, timeout=10)
            result["raw_available"] = resp.status == 200
        except Exception as e:
            logger.warning("check_availability 执行失败: %s", e)

        result["elapsed_ms"] = round((time.time() - t0) * 1000, 1)
        return result

    def clear_cache(self):
        self._cache.clear()
        self._cache_queue.clear()

    def _try_jina(self, url: str) -> str:
        for retry in range(self._max_retries + 1):
            try:
                encoded = quote_plus(url, safe="")
                req = URLRequest(
                    f"{self._JINA_READER}/{encoded}",
                    headers={
                        "Accept": "text/markdown",
                        "X-Return-Format": "markdown",
                    },
                )
                resp = urlopen(req, timeout=self._timeout)
                content = resp.read().decode("utf-8", errors="replace")

                if "MARKDOWN CONTENT" in content.upper() or len(content) > 100:
                    return content
            except Exception as e:
                logger.warning("_try_jina 执行失败: %s", e)
                if retry < self._max_retries:
                    time.sleep(1)
        return ""

    def _try_raw(self, url: str, platform: str = "web") -> str:
        for retry in range(self._max_retries + 1):
            try:
                headers = {
                    "User-Agent": self._USER_AGENTS[retry % len(self._USER_AGENTS)],
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                }

                cookie = self._cookies.get_cookie(platform)
                if cookie and cookie.is_valid():
                    headers["Cookie"] = cookie.to_header()

                req = URLRequest(url, headers=headers)
                resp = urlopen(req, timeout=self._timeout)

                content_type = resp.headers.get("Content-Type", "")
                if "text/html" in content_type or "application/json" in content_type:
                    return resp.read().decode("utf-8", errors="replace")

            except Exception as e:
                logger.warning("_try_raw 执行失败: %s", e)
                if retry < self._max_retries:
                    time.sleep(1)
        return ""

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "scrape_count": self._scrape_count,
            "cache_size": len(self._cache),
            "use_jina": self.use_jina,
            "timeout": self._timeout,
            "cookie_platforms": self._cookies.list_platforms(),
            "availability": self.check_availability(),
        }


__all__ = [
    "WebScraperEngine", "CookieManager", "CookieStore",
    "HTMLToMarkdown",
]
