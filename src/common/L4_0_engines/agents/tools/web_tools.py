# -*- coding: utf-8 -*-
"""
通用 HTTP 工具 — P76 系统侧真实手脚（web_tools 补丁模块）

提供 http_get 工具（真实 HTTP GET → 文本提取），注册进 BaseToolRegistry 统一
真相源，供模型 tool_call 网关调用。

L12 流量控制：进程内滑动窗口限流（默认 1/min，与 web_gateway default 剖面一致）；
响应体上限 max_bytes（默认 256KB）；超时 timeout_ms；L8 失败降级返回错误串。

硬约束：补丁方法论（逻辑全在本文件，real_tools.py ≤5 行接线）/ L8 / 限流。
"""

from __future__ import annotations

import logging
import os
import re
import time
from html.parser import HTMLParser
from typing import Any, Dict

from common.L3_0_base.base.tool.integrator import BaseToolIntegrator
from common.L3_0_base.base.tool.tool_registry import (
    FunctionTool, ToolCategory, ToolParameter,
)

logger = logging.getLogger(__name__)

_MAX_BYTES = int(os.environ.get("TIANDAO_HTTP_MAX_BYTES", "262144"))
_TIMEOUT_S = float(os.environ.get("TIANDAO_HTTP_TIMEOUT_S", "10"))
_RATE_PER_MIN = float(os.environ.get("TIANDAO_HTTP_RATE_PER_MIN", "1"))


class _RateLimiter:
    """进程内滑动窗口限流（L12）"""

    def __init__(self, per_min: float = 1.0):
        self.per_min = max(0.1, float(per_min))
        self._window: list = []

    def allow(self) -> bool:
        now = time.time()
        self._window = [t for t in self._window if now - t < 60.0]
        if len(self._window) >= max(1, int(self.per_min)):
            return False
        self._window.append(now)
        return True


_rate = _RateLimiter(_RATE_PER_MIN)


def _extract_title(html: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    return m.group(1).strip()[:100] if m else ""


def _html_to_text(html: str) -> str:
    class _P(HTMLParser):
        def __init__(self):
            super().__init__()
            self.parts: list = []
        def handle_data(self, data):
            d = " ".join(data.split())
            if d:
                self.parts.append(d)
    p = _P()
    try:
        p.feed(html)
    except Exception as e:  # noqa: BLE001 — 解析容错
        logger.warning("_html_to_text 执行失败: %s", e)
    return " ".join(p.parts)[:2000]


def http_get(url: str, timeout_ms: int = 10000) -> str:
    """真实 HTTP GET → 标题 + 正文文本（限流 + 大小上限 + 超时）"""
    u = str(url or "").strip()
    if not u.startswith(("http://", "https://")):
        return "参数错误: 仅支持 http/https URL"
    if not _rate.allow():
        return f"限流中({_RATE_PER_MIN:.0f}/min, L12 流量控制)"
    import urllib.request
    t0 = time.time()
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "TiandaoAgent/1.0"})
        with urllib.request.urlopen(req, timeout=max(1.0, timeout_ms / 1000.0)) as resp:
            raw = resp.read(_MAX_BYTES + 1)
            html = raw[:_MAX_BYTES].decode("utf-8", errors="replace")
        title = _extract_title(html)
        text = _html_to_text(html)
        ms = round((time.time() - t0) * 1000, 1)
        head = f"标题: {title}\n" if title else ""
        return f"{head}正文(前{len(text)}字):\n{text}\n[状态: {getattr(resp, 'status', 200)}, {ms}ms]"
    except Exception as e:  # noqa: BLE001 — L8 降级
        return f"请求失败: {str(e)[:150]}"


class RealWebToolsIntegrator(BaseToolIntegrator):
    """通用 HTTP 工具集成器（限流 + 默认受 L12 约束）"""

    tool_name = "real_web_tools"
    description = "通用 HTTP 请求工具 (http_get)"
    version = "1.0"

    def _do_register(self) -> Dict[str, Any]:
        from common.L4_0_engines.agents.tools.real_tools import get_default_registry
        reg = get_default_registry()
        reg.register(FunctionTool(
            name="http_get",
            description="真实 HTTP GET 请求并提取网页文本（限流，响应上限 256KB）",
            func=http_get,
            category=ToolCategory.SYSTEM,
            parameters=[
                ToolParameter(name="url", type="string",
                              description="http/https 完整 URL", required=True),
                ToolParameter(name="timeout_ms", type="int",
                              description="超时毫秒", default=10000),
            ],
            tags=["web", "http", "fetch"],
        ))
        logger.info("通用 HTTP 工具已注册: http_get (限流 %.0f/min)", _RATE_PER_MIN)
        return {"status": "ok", "registered": ["http_get"]}
