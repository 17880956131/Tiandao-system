# -*- coding: utf-8 -*-
"""
感知网关 MCP 网关 — 通过标准 MCP 协议暴露社交感知能力
=============================================================

对标 Agent-Reach 的 MCP 兼容设计:

  Agent-Reach:
    "作为一个 MCP 兼容的服务器，将自身的能力以结构化的'工具'形式对外暴露。
     只要是'理解' MCP 协议的 AI Agent，都可以自动发现并调用这些工具。"

  感知网关增强:
    将 SocialChannelAdapter + WebScraperEngine 的能力
    通过标准 MCP JSON-RPC 协议暴露为 6 个工具:

  tools/list:
    - perception_search_platform — 在指定平台搜索内容
    - perception_search_all      — 全平台并行搜索
    - perception_scrape          — 采集网页内容为 Markdown
    - perception_doctor          — 全频道健康检查
    - perception_set_cookie      — 配置平台 Cookie 认证
    - perception_read_content    — 读取指定平台内容详情

  MCP 协议: JSON-RPC 2.0 over stdio
    客户端 → stdin JSON → 服务端处理 → stdout JSON → 客户端

  对标 Agent-Reach 的 "零 API 密钥" 设计:
    - Jina Reader (免费)
    - old.reddit.com/.json (公开 API)
    - GitHub REST API (公开, 不要求认证)
    - YouTube oembed (公开)

用法:
  # 作为独立 MCP 服务器运行
  python -m perception_gateway.mcp_gateway

  # 在 MCP 客户端配置 (claude_desktop_config.json / .cursor/mcp.json)
  {
    "mcpServers": {
      "perception-social": {
        "command": "python",
        "args": ["-m", "perception_gateway.mcp_gateway"]
      }
    }
  }
"""

from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule
from common.L4_0_engines.desktop.services.data.fetcher_corpus_patch import \
    get_data_pipeline
from common.L4_0_engines.desktop.services.social.channel.adapter import \
    SocialChannelAdapter
from common.L4_0_engines.desktop.services.web.scraper.engine import \
    WebScraperEngine

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  MCP 工具定义 (JSON Schema)
# ═══════════════════════════════════════════════

_MCP_TOOLS = [
    {
        "name": "perception_search_platform",
        "description": "在指定社交/内容平台搜索内容。支持 web/twitter/reddit/github/youtube。对标 Agent-Reach 的零 API 密钥设计。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "platform": {
                    "type": "string",
                    "description": "平台名称",
                    "enum": ["web", "twitter", "reddit", "github", "youtube"],
                },
                "query": {
                    "type": "string",
                    "description": "搜索查询关键词",
                },
                "max_results": {
                    "type": "integer",
                    "description": "最大结果数 (默认 10, 最大 20)",
                    "default": 10,
                    "minimum": 1,
                    "maximum": 20,
                },
            },
            "required": ["platform", "query"],
        },
    },
    {
        "name": "perception_search_all",
        "description": "在所有已配置平台并行搜索。对标 Agent-Reach 的全平台搜索能力。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索查询关键词",
                },
                "max_results": {
                    "type": "integer",
                    "description": "每个平台最大结果数 (默认 5)",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "perception_scrape",
        "description": "采集任意网页并转为干净 Markdown。三级 fallback: Jina Reader → 原生请求+Cookie → 文本提取。对标 Agent-Reach 的零 API 密钥网页阅读。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "目标网页 URL",
                },
                "platform": {
                    "type": "string",
                    "description": "平台名 (用于 Cookie 选择, 默认 web)",
                    "default": "web",
                },
            },
            "required": ["url"],
        },
    },
    {
        "name": "perception_doctor",
        "description": "全频道健康检查。对标 Agent-Reach 的 agent-reach doctor 命令。返回每个频道的可用状态、认证状态和建议。",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "perception_set_cookie",
        "description": "为指定平台配置 Cookie 认证。对标 Agent-Reach 的 Cookie-Editor 流程。Cookie 仅存储在本地,不上传。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "platform": {
                    "type": "string",
                    "description": "平台名 (twitter/reddit/github)",
                },
                "cookie_json": {
                    "type": "string",
                    "description": "Cookie JSON 字符串 (Cookie-Editor 导出格式) 或文件路径",
                },
            },
            "required": ["platform", "cookie_json"],
        },
    },
    {
        "name": "perception_read_content",
        "description": "读取指定平台的内容详情。对标 Agent-Reach 的单条内容阅读。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "platform": {
                    "type": "string",
                    "description": "平台名称",
                    "enum": ["web", "twitter", "reddit", "github", "youtube"],
                },
                "url_or_id": {
                    "type": "string",
                    "description": "内容 URL 或 ID (GitHub 格式: owner/repo)",
                },
            },
            "required": ["platform", "url_or_id"],
        },
    },
]


# ═══════════════════════════════════════════════
#  感知网关 MCP 网关
# ═══════════════════════════════════════════════

class PerceptionMCPGateway(BaseModule):
    """感知网关 MCP 网关 — 对标 Agent-Reach MCP Server

    通过标准 MCP JSON-RPC 协议暴露社交感知能力。

    协议:
      tools/list → 返回 6 个工具的 JSON Schema
      tools/call → 调用指定工具并返回结构化结果
    """

    _arch_meta = {
        "name": "perception_mcp_gateway",
        "brain_region": "ventrolateral_pfc",
        "brain_function": "腹外侧前额叶 — MCP协议网关与外部工具调用",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "handle_mcp_request",
        "description": "通过MCP协议暴露社交感知能力",
    }

    _SERVER_NAME = "perception-social"
    _SERVER_VERSION = "1.0.0"

    def __init__(self):
        super().__init__(name="perception_mcp_gateway")
        self._adapter = None
        self._scraper = None
        self._corpus_pipeline = None
        self._call_count = 0
        self._log: List[Dict] = []

    def _get_adapter(self):
        if self._adapter is None:
            self._adapter = SocialChannelAdapter()
            self._adapter.register_all_presets()
        return self._adapter

    def _get_scraper(self):
        if self._scraper is None:
            self._scraper = WebScraperEngine()
        return self._scraper

    def _get_corpus_pipeline(self):
        """[P573续 P2] 语料门控管道懒加载（L8：装配失败 → None，抓取不受影响）"""
        if self._corpus_pipeline is None:
            try:
                self._corpus_pipeline = get_data_pipeline()
            except Exception as e:  # noqa: BLE001 — L8 降级
                logger.warning("语料门控管道装配失败（scraper 产出不入库）: %s", e)
        return self._corpus_pipeline

    # ═══════════════════════════════════════════
    #  MCP JSON-RPC 入口
    # ═══════════════════════════════════════════

    def handle_request(self, request: Dict) -> Optional[Dict]:
        method = request.get("method", "")
        msg_id = request.get("id")

        if "initialized" in method:
            return None

        if method == "tools/list":
            return self._response(msg_id, {"tools": _MCP_TOOLS})

        if method == "tools/call":
            tool_name = request.get("params", {}).get("name", "")
            tool_args = request.get("params", {}).get("arguments", {})
            return self._call_tool(msg_id, tool_name, tool_args)

        if method in ("prompts/list", "resources/list"):
            return self._response(msg_id, {method.split("/")[0]: []})

        return self._error(msg_id, -32601, f"未知方法: {method}") if msg_id is not None else None

    def _call_tool(self, msg_id: Any, tool_name: str, args: Dict) -> Optional[Dict]:
        self._call_count += 1
        t0 = time.time()

        handlers = {
            "perception_doctor": self._tool_doctor,
            "perception_search_platform": self._tool_search_platform,
            "perception_search_all": self._tool_search_all,
            "perception_scrape": self._tool_scrape,
            "perception_set_cookie": self._tool_set_cookie,
            "perception_read_content": self._tool_read_content,
        }

        handler = handlers.get(tool_name)
        if handler is None:
            return self._error(msg_id, -32602, f"未知工具: {tool_name}")

        try:
            result = handler(args)
            result["elapsed_ms"] = int((time.time() - t0) * 1000)

            self._log.append({
                "tool": tool_name, "args": str(args)[:200],
                "elapsed_ms": result["elapsed_ms"],
                "ok": result.get("ok", True),
            })

            return self._response(msg_id, {
                "content": [
                    {"type": "text", "text": json.dumps(
                        result, ensure_ascii=False, indent=2,
                    )},
                ],
            })
        except Exception as e:
            return self._error(msg_id, -32000, f"{e}\n{traceback.format_exc()[:500]}")

    # ═══════════════════════════════════════════
    #  6 个 MCP 工具实现
    # ═══════════════════════════════════════════

    def _tool_doctor(self, _args: Dict) -> Dict:
        summary = self._get_adapter().doctor_summary()
        return {
            "ok": True, "action": "doctor", "summary": summary,
            "message": (
                f"健康度 {summary['health_pct']:.0f}% — "
                f"{summary['ok']} OK / {summary['degraded']} 降级 / "
                f"{summary['disabled']} 禁用"
            ),
        }

    def _tool_search_platform(self, args: Dict) -> Dict:
        platform, query = args["platform"], args["query"]
        max_r = min(args.get("max_results", 10), 20)
        results = self._get_adapter().search(platform, query, max_r)
        return {
            "ok": True, "action": "search", "platform": platform,
            "query": query, "n_results": len(results),
            "results": [r.to_markdown()[:500] for r in results],
            "urls": [r.url for r in results],
        }

    def _tool_search_all(self, args: Dict) -> Dict:
        query = args["query"]
        max_r = min(args.get("max_results", 5), 10)
        all_r = self._get_adapter().search_all(query, max_r)
        summary = {
            p: {"count": len(items), "titles": [r.title[:80] for r in items[:3]]}
            for p, items in all_r.items() if items
        }
        return {
            "ok": True, "action": "search_all", "query": query,
            "total_hits": sum(len(v) for v in all_r.values()),
            "platforms_searched": len(all_r), "summary": summary,
        }

    def _tool_scrape(self, args: Dict) -> Dict:
        url, platform = args["url"], args.get("platform", "web")
        r = self._get_scraper().scrape(url, platform)
        result = {
            "ok": bool(r.get("content_md")), "action": "scrape",
            "url": url, "platform": platform,
            "source": r.get("source", "none"),
            "title": r.get("title", ""),
            "content_length": r.get("content_length", 0),
            "content_md": r.get("content_md", "")[:3000],
            "elapsed_ms": r.get("elapsed_ms", 0),
        }
        # [P573续 P2] scraper 产出 → 同一语料门控（L10 标注 web_scrape；
        # 门控/去重/限流复用 P1 三重保护，L8 故障不影响抓取响应）
        pipeline = self._get_corpus_pipeline()
        if pipeline is not None and result["ok"]:
            corpus = pipeline.ingest_scrape_result(r)
            result["corpus_kept"] = corpus.get("scrape_kept", 0)
            if corpus.get("scrape_note"):
                result["corpus_note"] = corpus["scrape_note"]
        return result

    def _tool_set_cookie(self, args: Dict) -> Dict:
        platform, cookie_json = args["platform"], args["cookie_json"]
        cm = self._get_scraper()._cookies
        store = cm.set_cookie(platform, cookie_json)
        return {
            "ok": True, "action": "set_cookie", "platform": platform,
            "cookie_count": len(store.cookies),
            "message": f"Cookie 已保存 ({platform}, {len(store.cookies)} 条)。仅存储在本地,不上传。",
            "stored_at": store.loaded_at,
        }

    def _tool_read_content(self, args: Dict) -> Dict:
        platform, uid = args["platform"], args["url_or_id"]
        r = self._get_adapter().read(platform, uid)
        if r:
            return {
                "ok": True, "action": "read", "platform": platform,
                "url_or_id": uid, "title": r.title, "author": r.author,
                "content": r.content[:2000], "markdown": r.to_markdown()[:3000],
            }
        return {
            "ok": False, "action": "read", "platform": platform,
            "url_or_id": uid, "message": f"无法读取 {platform} 内容",
        }

    # ═══════════════════════════════════════════
    #  JSON-RPC 辅助
    # ═══════════════════════════════════════════

    def _response(self, msg_id: Any, result: Dict) -> Dict:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _error(self, msg_id: Any, code: int, message: str) -> Dict:
        return {
            "jsonrpc": "2.0", "id": msg_id,
            "error": {"code": code, "message": message},
        }

    # ═══════════════════════════════════════════
    #  stdio 运行
    # ═══════════════════════════════════════════

    def run_stdio(self):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                continue
            response = self.handle_request(request)
            if response is not None:
                sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                sys.stdout.flush()

    def get_statistics(self) -> Dict:
        return {
            "server_name": self._SERVER_NAME,
            "server_version": self._SERVER_VERSION,
            "n_tools": len(_MCP_TOOLS),
            "call_count": self._call_count,
            "recent_calls": self._log[-20:],
        }


# 向后兼容别名（品牌名 → 中性名）
TianWangMCPGateway = PerceptionMCPGateway


# ═══════════════════════════════════════════════
#  CLI 入口
# ═══════════════════════════════════════════════

def main():
    """MCP 服务器 CLI 入口"""
    logging.basicConfig(
        level=logging.WARNING, format="[%(levelname)s] %(message)s",
        stream=sys.stderr,
    )
    PerceptionMCPGateway().run_stdio()


if __name__ == "__main__":
    main()


__all__ = ["PerceptionMCPGateway", "TianWangMCPGateway", "main", "_MCP_TOOLS"]
