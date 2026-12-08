# -*- coding: utf-8 -*-
"""社交频道适配器 — A类接线型（保留：适配接线）

接线模式: 适配接线
保留原因: 对标Agent-Reach可插拔频道架构，含6+频道的搜索/读取/自检适配逻辑

对标 Panniantong/Agent-Reach 架构:
  - 每个频道是独立的 SocialChannel 子类
  - 支持 Doctor 自检 (对标 agent-reach doctor)
  - Cookie 认证优先 (对标 Agent-Reach 零 API 密钥设计)
  - 统一 search/read 接口

与天网联动:
  SocialChannelAdapter → 天网感知 → 认知矩阵注入 → 三线验证

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""


from __future__ import annotations

from common.L3_0_base import BaseModule
import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import Request as URLRequest
from urllib.request import urlopen

import numpy as np

from common.L1_0_definitions.types.desktop.channel_adapter_types import (
    ChannelStatus,
    AuthMethod,
    ChannelConfig,
    ChannelDoctorReport,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  数据模型（纯类型已下沉到 L1，本地仅保留含业务方法的类型）
# ═══════════════════════════════════════════════

@dataclass
class SocialSearchResult:
    """社交搜索统一结果"""
    platform: str = ""
    title: str = ""
    url: str = ""
    author: str = ""
    content: str = ""
    timestamp: str = ""
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        return (
            f"### [{self.platform}] {self.title}\n"
            f"**作者**: {self.author} | **时间**: {self.timestamp}\n\n"
            f"{self.content[:500]}\n\n"
            f"🔗 {self.url}"
        )


# ═══════════════════════════════════════════════
#  抽象频道基类
# ═══════════════════════════════════════════════

class SocialChannel(ABC, BaseModule):
    """社交频道抽象基类 — 对标 Agent-Reach channels/*.py

    每个平台频道必须实现:
      - check():  检测上游工具可用性
      - search(): 搜索内容
      - read():   读取内容
      - get_info(): 获取频道信息
    """

    def __init__(self, config: ChannelConfig = None):
        self.config = config or ChannelConfig()
        self._search_count = 0
        self._read_count = 0

    @abstractmethod
    def check(self) -> ChannelDoctorReport:
        """对标 agent-reach doctor — 自检上游工具是否可用"""
        ...

    @abstractmethod
    def search(self, query: str, max_results: int = 10) -> List[SocialSearchResult]:
        ...

    @abstractmethod
    def read(self, url_or_id: str) -> Optional[SocialSearchResult]:
        ...

    def get_config(self) -> ChannelConfig:
        return self.config

    def get_statistics(self) -> Dict:
        return {
            "name": self.config.name,
            "search_count": self._search_count,
            "read_count": self._read_count,
            "auth_method": self.config.auth_method.value,
            "enabled": self.config.enabled,
        }


# ═══════════════════════════════════════════════
#  具体频道实现
# ═══════════════════════════════════════════════

class WebChannel(SocialChannel):
    """通用网页频道 — 对标 Agent-Reach web.py (Jina Reader)"""

    def __init__(self, config: ChannelConfig = None):
        super().__init__(config or ChannelConfig(
            name="web", display_name="网页", icon="🌐",
            auth_method=AuthMethod.NONE, upstream_tool="Jina Reader",
        ))

    def check(self) -> ChannelDoctorReport:
        report = ChannelDoctorReport(name="web")
        try:
            req = URLRequest("https://r.jina.ai/http://example.com", headers={
                "Accept": "text/markdown",
            })
            resp = urlopen(req, timeout=10)
            report.status = ChannelStatus.OK if resp.status == 200 else ChannelStatus.DEGRADED
            report.upstream_available = True
        except Exception as e:
            report.status = ChannelStatus.DEGRADED
            report.errors.append(f"Jina Reader unreachable: {e}")
            report.suggestions.append("检查网络连接或切换到其他 Reader")
        return report

    def search(self, query: str, max_results: int = 10) -> List[SocialSearchResult]:
        self._search_count += 1
        results = []

        try:
            url = f"https://r.jina.ai/https://www.google.com/search?q={query.replace(' ', '+')}"
            req = URLRequest(url, headers={
                "Accept": "text/markdown",
                "X-Return-Format": "markdown",
            })
            resp = urlopen(req, timeout=15)
            content = resp.read().decode("utf-8", errors="replace")

            links = re.findall(r'\[([^\]]+)\]\(([^)]+)\)', content)
            for title, link in links[:max_results]:
                results.append(SocialSearchResult(
                    platform="web", title=title, url=link,
                    content=content[:300],
                ))
        except Exception as e:
            logger.warning("search 执行失败: %s", e)

        return results

    def read(self, url_or_id: str) -> Optional[SocialSearchResult]:
        self._read_count += 1
        try:
            req = URLRequest(f"https://r.jina.ai/{url_or_id}", headers={
                "Accept": "text/markdown",
            })
            resp = urlopen(req, timeout=15)
            content = resp.read().decode("utf-8", errors="replace")

            title = ""
            lines = content.split("\n")
            for line in lines[:5]:
                if line.startswith("Title:"):
                    title = line.replace("Title:", "").strip()
                    break

            return SocialSearchResult(
                platform="web", title=title or url_or_id,
                url=url_or_id, content=content[:2000],
            )
        except Exception as e:
            logger.warning("read 执行失败: %s", e)
            return None


class TwitterChannel(SocialChannel):
    """Twitter/X 频道 — 对标 Agent-Reach twitter.py (twitter-cli)"""

    def __init__(self, config: ChannelConfig = None, cookie_path: str = ""):
        super().__init__(config or ChannelConfig(
            name="twitter", display_name="Twitter/X", icon="🐦",
            auth_method=AuthMethod.COOKIE, upstream_tool="twitter-cli",
        ))
        self.cookie_path = cookie_path

    def check(self) -> ChannelDoctorReport:
        report = ChannelDoctorReport(name="twitter")
        report.auth_ok = bool(self.cookie_path and Path(self.cookie_path).exists())

        if not report.auth_ok:
            report.status = ChannelStatus.DISABLED
            report.suggestions.append("配置 Twitter Cookie: 浏览器登录 → Cookie-Editor 导出 → 保存到 ~/.agent-reach/cookies")
        else:
            report.status = ChannelStatus.OK
            report.upstream_available = True
        return report

    def search(self, query: str, max_results: int = 10) -> List[SocialSearchResult]:
        self._search_count += 1
        results = []

        content = self._read_webpage(
            f"https://nitter.net/search?f=tweets&q={query.replace(' ', '+')}"
        )
        if content:
            tweets = re.findall(
                r'<div class="tweet-content[^"]*"[^>]*>(.*?)</div>',
                content, re.DOTALL,
            )
            for tweet_html in tweets[:max_results]:
                clean = self._html_to_text(tweet_html)
                if clean:
                    results.append(SocialSearchResult(
                        platform="twitter", title=clean[:100],
                        content=clean, author="",
                    ))

        return results

    def read(self, url_or_id: str) -> Optional[SocialSearchResult]:
        self._read_count += 1
        content = self._read_webpage(url_or_id)
        if content:
            return SocialSearchResult(
                platform="twitter", title="Tweet",
                url=url_or_id, content=self._html_to_text(content),
            )
        return None

    def _read_webpage(self, url: str) -> str:
        try:
            req = URLRequest(url, headers={
                "User-Agent": "Mozilla/5.0 (compatible; Tiandao/1.0)",
                "Accept": "text/html,application/xhtml+xml",
            })
            resp = urlopen(req, timeout=15)
            return resp.read().decode("utf-8", errors="replace")
        except Exception as e:
            logger.warning("_read_webpage 执行失败: %s", e)
            return ""

    def _html_to_text(self, html: str) -> str:
        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"&[a-z]+;", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()


class RedditChannel(SocialChannel):
    """Reddit 频道 — 对标 Agent-Reach reddit.py (rdt-cli)"""

    def __init__(self, config: ChannelConfig = None):
        super().__init__(config or ChannelConfig(
            name="reddit", display_name="Reddit", icon="📖",
            auth_method=AuthMethod.COOKIE, upstream_tool="rdt-cli",
        ))

    def check(self) -> ChannelDoctorReport:
        report = ChannelDoctorReport(name="reddit")
        try:
            r = urlopen(URLRequest(
                "https://old.reddit.com/r/all/hot.json?limit=1",
                headers={"User-Agent": "Tiandao/1.0"},
            ), timeout=10)
            report.status = ChannelStatus.OK if r.status == 200 else ChannelStatus.DEGRADED
            report.upstream_available = True
        except Exception as e:
            report.status = ChannelStatus.DEGRADED
            report.errors.append(str(e))
        return report

    def search(self, query: str, max_results: int = 10) -> List[SocialSearchResult]:
        self._search_count += 1
        results = []

        try:
            url = f"https://old.reddit.com/r/all/search.json?q={query.replace(' ', '+')}&limit={max_results}"
            req = URLRequest(url, headers={"User-Agent": "Tiandao/1.0"})
            resp = urlopen(req, timeout=15)
            data = json.loads(resp.read().decode())

            for post in data.get("data", {}).get("children", [])[:max_results]:
                p = post["data"]
                results.append(SocialSearchResult(
                    platform="reddit",
                    title=p.get("title", ""),
                    url=f"https://reddit.com{p.get('permalink', '')}",
                    author=p.get("author", ""),
                    content=p.get("selftext", "")[:500],
                    score=p.get("score", 0),
                    metadata={
                        "subreddit": p.get("subreddit", ""),
                        "num_comments": p.get("num_comments", 0),
                    },
                ))
        except Exception as e:
            logger.warning("search 执行失败: %s", e)

        return results

    def read(self, url_or_id: str) -> Optional[SocialSearchResult]:
        self._read_count += 1
        try:
            url = f"{url_or_id}.json" if "reddit.com" in url_or_id else f"https://old.reddit.com{url_or_id}.json"
            req = URLRequest(url, headers={"User-Agent": "Tiandao/1.0"})
            resp = urlopen(req, timeout=15)
            data = json.loads(resp.read().decode())
            post = data[0]["data"]["children"][0]["data"]

            return SocialSearchResult(
                platform="reddit",
                title=post.get("title", ""),
                url=url_or_id,
                author=post.get("author", ""),
                content=f"{post.get('selftext', '')}\n\n---\nComments: {post.get('num_comments', 0)}",
            )
        except Exception as e:
            logger.warning("read 执行失败: %s", e)
            return None


class GitHubChannel(SocialChannel):
    """GitHub 频道 — 对标 Agent-Reach github.py (gh CLI)"""

    def __init__(self, config: ChannelConfig = None):
        super().__init__(config or ChannelConfig(
            name="github", display_name="GitHub", icon="📦",
            auth_method=AuthMethod.NONE, upstream_tool="gh CLI",
        ))

    def check(self) -> ChannelDoctorReport:
        report = ChannelDoctorReport(name="github")
        try:
            r = urlopen(URLRequest(
                "https://api.github.com/repos/Panniantong/Agent-Reach",
                headers={"Accept": "application/vnd.github+json", "User-Agent": "Tiandao"},
            ), timeout=10)
            report.status = ChannelStatus.OK if r.status == 200 else ChannelStatus.DEGRADED
            report.upstream_available = True
        except Exception as e:
            logger.debug("check 执行失败: %s", e)
            report.status = ChannelStatus.DEGRADED
        return report

    def search(self, query: str, max_results: int = 10) -> List[SocialSearchResult]:
        self._search_count += 1
        results = []

        try:
            url = f"https://api.github.com/search/repositories?q={query.replace(' ', '+')}&per_page={max_results}"
            req = URLRequest(url, headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "Tiandao",
            })
            resp = urlopen(req, timeout=15)
            data = json.loads(resp.read().decode())

            for item in data.get("items", [])[:max_results]:
                results.append(SocialSearchResult(
                    platform="github",
                    title=item.get("full_name", ""),
                    url=item.get("html_url", ""),
                    author=item.get("owner", {}).get("login", ""),
                    content=item.get("description", ""),
                    score=item.get("stargazers_count", 0),
                    metadata={
                        "language": item.get("language", ""),
                        "stars": item.get("stargazers_count", 0),
                        "topics": item.get("topics", []),
                    },
                ))
        except Exception as e:
            logger.warning("search 执行失败: %s", e)

        return results

    def read(self, url_or_id: str) -> Optional[SocialSearchResult]:
        self._read_count += 1
        # url_or_id 格式: owner/repo
        try:
            url = f"https://api.github.com/repos/{url_or_id}"
            req = URLRequest(url, headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "Tiandao",
            })
            resp = urlopen(req, timeout=15)
            data = json.loads(resp.read().decode())

            return SocialSearchResult(
                platform="github",
                title=data.get("full_name", ""),
                url=data.get("html_url", ""),
                content=data.get("description", "") + "\n\n"
                + f"⭐ {data.get('stargazers_count', 0)} | 🍴 {data.get('forks_count', 0)}"
                + f" | {data.get('language', '')}",
                metadata={"topics": data.get("topics", [])},
            )
        except Exception as e:
            logger.warning("read 执行失败: %s", e)
            return None


# ═══════════════════════════════════════════════
#  YouTube / B站 视频频道
# ═══════════════════════════════════════════════

class YouTubeChannel(SocialChannel):
    """YouTube 频道 — 对标 Agent-Reach youtube.py (yt-dlp)"""

    def __init__(self, config: ChannelConfig = None):
        super().__init__(config or ChannelConfig(
            name="youtube", display_name="YouTube", icon="📺",
            auth_method=AuthMethod.NONE, upstream_tool="yt-dlp",
        ))

    def check(self) -> ChannelDoctorReport:
        report = ChannelDoctorReport(name="youtube")
        try:
            r = urlopen(URLRequest("https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v=dQw4w9WgXcQ"), timeout=10)
            report.status = ChannelStatus.OK if r.status == 200 else ChannelStatus.DEGRADED
            report.upstream_available = True
        except Exception as e:
            logger.debug("check 执行失败: %s", e)
            report.status = ChannelStatus.DEGRADED
        return report

    def search(self, query: str, max_results: int = 10) -> List[SocialSearchResult]:
        self._search_count += 1
        return []  # 需要 yt-dlp 完整支持

    def read(self, url_or_id: str) -> Optional[SocialSearchResult]:
        self._read_count += 1
        try:
            oembed_url = f"https://www.youtube.com/oembed?url={url_or_id}&format=json"
            req = URLRequest(oembed_url, timeout=10)
            resp = urlopen(req)
            data = json.loads(resp.read().decode())

            return SocialSearchResult(
                platform="youtube",
                title=data.get("title", ""),
                url=url_or_id,
                author=data.get("author_name", ""),
                content=f"Video: {data.get('title', '')}",
            )
        except Exception as e:
            logger.warning("read 执行失败: %s", e)
            return None


class DouyinChannel(SocialChannel):
    """抖音频道 — 支持抖音内容搜索和学习"""

    def __init__(self, config: ChannelConfig = None):
        super().__init__(config or ChannelConfig(
            name="douyin", display_name="抖音", icon="🎵",
            auth_method=AuthMethod.NONE, upstream_tool="douyin-scraper",
            description="抖音视频内容搜索与学习",
        ))

    def check(self) -> ChannelDoctorReport:
        report = ChannelDoctorReport(name="douyin")
        try:
            req = URLRequest(
                "https://www.douyin.com",
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            )
            r = urlopen(req, timeout=10)
            report.status = ChannelStatus.OK if r.status == 200 else ChannelStatus.DEGRADED
            report.upstream_available = True
        except Exception as e:
            report.status = ChannelStatus.DEGRADED
            report.errors.append(f"抖音访问失败: {e}")
        return report

    def search(self, query: str, max_results: int = 10) -> List[SocialSearchResult]:
        self._search_count += 1
        results = []

        try:
            url = f"https://www.douyin.com/search/{query}"
            content = self._fetch_html(url)
            
            if content:
                videos = re.findall(
                    r'<a[^>]*href="([^"]*video/[^"]*)"[^>]*title="([^"]*)"',
                    content
                )[:max_results]
                
                for video_url, title in videos:
                    full_url = f"https://www.douyin.com{video_url}" if video_url.startswith("/") else video_url
                    results.append(SocialSearchResult(
                        platform="douyin",
                        title=title,
                        url=full_url,
                        author="",
                        content=f"抖音视频: {title}",
                        score=0.0,
                        metadata={"type": "video"},
                    ))
        except Exception as e:
            logger.warning("search 执行失败: %s", e)

        return results

    def read(self, url_or_id: str) -> Optional[SocialSearchResult]:
        self._read_count += 1
        try:
            content = self._fetch_html(url_or_id)
            if content:
                title_match = re.search(r'<title[^>]*>([^<]+)</title>', content)
                title = title_match.group(1) if title_match else "抖音视频"
                
                desc_match = re.search(r'<meta[^>]*name="description"[^>]*content="([^"]+)"', content)
                description = desc_match.group(1) if desc_match else ""

                return SocialSearchResult(
                    platform="douyin",
                    title=title,
                    url=url_or_id,
                    author="",
                    content=description[:500],
                    metadata={"type": "video"},
                )
        except Exception as e:
            logger.warning("read 执行失败: %s", e)
        return None

    def _fetch_html(self, url: str) -> str:
        try:
            req = URLRequest(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Referer": "https://www.douyin.com/",
            })
            resp = urlopen(req, timeout=15)
            return resp.read().decode("utf-8", errors="replace")
        except Exception as e:
            logger.warning("_fetch_html 执行失败: %s", e)
            return ""


# ═══════════════════════════════════════════════
#  SocialChannelAdapter
# ═══════════════════════════════════════════════

class SocialChannelAdapter(BaseModule):
    """社交频道适配器 — 对标 Agent-Reach 的可插拔频道架构

    管理所有注册的社交频道, 提供统一的 search/read/doctor 接口。

    对标 Agent-Reach 的:
      - channels/ 目录 → 频道注册表
      - agent-reach doctor → doctor()
      - 统一的 search/read 接口
    """

    _PRESET_CHANNELS = {
        "web": WebChannel,
        "twitter": TwitterChannel,
        "reddit": RedditChannel,
        "github": GitHubChannel,
        "youtube": YouTubeChannel,
        "douyin": DouyinChannel,
    }

    def __init__(self):
        self._channels: Dict[str, SocialChannel] = {}
        self._search_count = 0
        self._read_count = 0

    def register(self, channel: SocialChannel):
        """注册频道 — 对标 Agent-Reach 的可插拔架构"""
        name = channel.config.name
        self._channels[name] = channel

    def register_preset(self, name: str, **kwargs) -> Optional[SocialChannel]:
        """注册预设频道"""
        cls = self._PRESET_CHANNELS.get(name)
        if cls:
            ch = cls(**kwargs)
            self.register(ch)
            return ch
        return None

    def register_all_presets(self) -> int:
        """注册所有预设频道"""
        count = 0
        for name in self._PRESET_CHANNELS:
            if name not in self._channels:
                self.register_preset(name)
                count += 1
        return count

    def unregister(self, name: str) -> bool:
        if name in self._channels:
            del self._channels[name]
            return True
        return False

    def search(self, channel_name: str, query: str,
                max_results: int = 10) -> List[SocialSearchResult]:
        """单频道搜索"""
        ch = self._channels.get(channel_name)
        if not ch or not ch.config.enabled:
            return []
        self._search_count += 1
        return ch.search(query, max_results)

    def search_all(self, query: str, max_results: int = 5,
                    channels: List[str] = None) -> Dict[str, List[SocialSearchResult]]:
        """多频道并行搜索 — 对标 Agent-Reach 全平台搜索"""
        results = {}
        target = channels or list(self._channels.keys())

        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(target))) as pool:
            futures = {
                pool.submit(self.search, name, query, max_results): name
                for name in target
            }
            for future in concurrent.futures.as_completed(futures):
                name = futures[future]
                try:
                    r = future.result(timeout=20)
                    if r:
                        results[name] = r
                except Exception as e:
                    logger.warning("search_all 执行失败: %s", e)

        return results

    def read(self, channel_name: str,
              url_or_id: str) -> Optional[SocialSearchResult]:
        """读取单条内容"""
        ch = self._channels.get(channel_name)
        if not ch or not ch.config.enabled:
            return None
        self._read_count += 1
        return ch.read(url_or_id)

    def doctor(self) -> List[ChannelDoctorReport]:
        """全频道自检 — 对标 agent-reach doctor"""
        reports = []
        for name, ch in self._channels.items():
            try:
                t0 = time.time()
                report = ch.check()
                report.latency_ms = (time.time() - t0) * 1000
                reports.append(report)
            except Exception as e:
                reports.append(ChannelDoctorReport(
                    name=name, status=ChannelStatus.DISABLED,
                    errors=[str(e)],
                ))
        return reports

    def doctor_summary(self) -> Dict[str, Any]:
        """自检摘要"""
        reports = self.doctor()
        ok = sum(1 for r in reports if r.status == ChannelStatus.OK)
        degraded = sum(1 for r in reports if r.status == ChannelStatus.DEGRADED)
        disabled = sum(1 for r in reports if r.status == ChannelStatus.DISABLED)

        return {
            "total": len(reports),
            "ok": ok,
            "degraded": degraded,
            "disabled": disabled,
            "health_pct": round(ok / max(len(reports), 1) * 100, 1),
            "channels": [{
                "name": r.name, "status": r.status.value,
                "auth_ok": r.auth_ok, "latency_ms": round(r.latency_ms, 1),
                "errors": r.errors, "suggestions": r.suggestions,
            } for r in reports],
        }

    def list_channels(self) -> List[Dict]:
        return [ch.get_statistics() for ch in self._channels.values()]

    def get_channel_configs(self) -> List[ChannelConfig]:
        return [ch.config for ch in self._channels.values()]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "n_channels": len(self._channels),
            "search_count": self._search_count,
            "read_count": self._read_count,
            "channels": self.list_channels(),
        }


__all__ = [
    "SocialChannelAdapter", "SocialChannel", "ChannelConfig",
    "ChannelDoctorReport", "ChannelStatus", "AuthMethod",
    "SocialSearchResult",
    "WebChannel", "TwitterChannel", "RedditChannel",
    "GitHubChannel", "YouTubeChannel", "DouyinChannel",
]
