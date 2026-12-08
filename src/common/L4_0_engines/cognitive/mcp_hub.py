# -*- coding: utf-8 -*-
"""
MCP 工具网关（MCPHub）— 主系统侧 MCP client 模块（Phase 9-MCP）

背景（缸中之脑分析，2026-08-02）：
  "大模型只会预测下一个词，查不了库、发不了消息、碰不到系统"——MCP 统一协议
  给模型接工具。项目已有对外 MCP server（systems/tianwang/mcp_gateway.py），
  本模块补"对内"：主系统作为 MCP client 接入外部 MCP server 工具，
  同时把项目内部能力（联网/记忆/意识度量/计量）收敛为标准工具，
  工具结果经 HUD tool_hint 通道注入全脑模型（不违背"模型不嵌网络"）。

机制：
  1. 配置驱动 configs/model/cognitive/mcp_tools.yaml（tools 注册：type=internal | mcp_client）
  2. internal：项目内部能力（web_query / memory_query / consciousness_metrics / token_meter_report）
  3. mcp_client：stdio JSON-RPC 2.0 连接外部 MCP server（复用天网网关协议范式），
     动态发现 tools/list，经 tools/call 调用
  4. invoke(tool, args)：白名单 + JSON Schema 参数校验 + 节流 + TokenMeter 计量
  5. maybe_invoke(perception)：从感知意图提取工具请求（_tool_request 或 "@工具名 参数"）
     → 调用 → 写 perception["_hud"]["tool_hint"]
  6. L8 动态激活优雅降级 + L13 激活报告

依赖: web_fetcher/gateway.py + token_meter.py + hilbert/registry.py + recursive_cognition/memory.py
（均不修改原文件）
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import subprocess
import time
from functools import partial
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton
from common.L4_0_engines.cognitive.mcp_hub_admin_mixin import (
    MCPHubAdminMixin)
from common.L4_0_engines.cognitive.mcp_hub_discovery_mixin import (
    MCPHubDiscoveryMixin)
from common.L4_0_engines.cognitive.mcp_hub_rescan_mixin import (
    MCPHubRescanMixin)
from common.L4_0_engines.cognitive.mcp_hub_governance_mixin import (
    MCPHubGovernanceMixin)

logger = logging.getLogger("MCPHub")

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_ROOT, "configs", "mcp_tools.yaml")
# P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
# 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("mcp_tools", required=False)
    if _routed:
        _DEFAULT_CONFIG_PATH = _routed
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("mcp_hub 执行失败: %s", e)
_DEFAULT_TOKEN_DIR = os.path.join(_ROOT, "data", "token_usage")
_DEFAULT_RATE_LIMIT = 5.0      # 默认节流（秒/工具）
_DEFAULT_MAX_TOOL_LEN = 1200   # 工具结果注入最大字符数（防爆感知语义）

_MCP_PROTOCOL_VERSION = "2024-11-05"


def _load_config() -> Dict[str, Any]:
    """加载 MCP 工具配置（缺文件/解析失败 → 空配置，L8 降级）"""
    try:
        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("mcp", {}) or {}
    except Exception as e:
        logger.warning("MCP 工具配置加载失败: %s", e)
    return {}


class MCPHub(MCPHubAdminMixin, MCPHubDiscoveryMixin,
             MCPHubRescanMixin,
             MCPHubGovernanceMixin, BaseSingleton):
    """MCP 工具网关（单例）——主系统侧 MCP client + 内部能力工具化"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self._rate_limit = float(cfg.get("rate_limit_seconds", _DEFAULT_RATE_LIMIT))
        self._tools_cfg: List[Dict[str, Any]] = cfg.get("tools", []) or []
        self._external_cfg: List[Dict[str, Any]] = cfg.get("external_servers", []) or []

        # 运行时注册表
        self._tool_handlers: Dict[str, Any] = {}    # tool_name -> callable(args)->str
        self._tool_schemas: Dict[str, Dict[str, Any]] = {}  # tool_name -> inputSchema
        self._external_servers: Dict[str, Dict[str, Any]] = {}  # server_key -> {proc, tools, ok}
        self._last_call: Dict[str, float] = {}
        self._call_stats: Dict[str, Dict[str, Any]] = {}
        self._msg_seq = 0

        if not self.enabled:
            self.failed_reason = "mcp.enabled=false（L8 降级，工具注入关闭）"
            logger.warning("MCP 工具网关已禁用")
            return

        try:
            self._register_internal_tools()
            self._connect_external_servers()
            self._admin_post_init(cfg)   # [P834] 运行时管理 Mixin 初始化
            self._discovery_post_init(cfg)  # [P838] 自动发现层 Mixin 初始化
            self._rescan_post_init(cfg)   # [P839] 周期 rescan 线程 Mixin 初始化
            if self._tool_handlers:
                self.ok = True
                logger.info("MCP 工具网关激活: 内部工具=%d 外部服务=%d 总工具=%d",
                            len([n for n, h in self._tool_handlers.items()
                                 if getattr(h, "__name__", "").startswith("_tool_")]),
                            len(self._external_servers),
                            len(self._tool_handlers))
            else:
                self.failed_reason = "无可用工具（内部/外部均失败）"
                logger.warning("MCP 工具网关无可用工具")
        except Exception as e:
            self.ok = False
            self.failed_reason = f"{type(e).__name__}: {e}"
            logger.warning("MCP 工具网关初始化失败（L8 降级）: %s", e)

    # ── 内部能力工具化（项目内部，禁止重造）──

    def _register_internal_tools(self) -> None:
        for tc in self._tools_cfg:
            if tc.get("type") != "internal":
                continue
            name = tc.get("name", "")
            if not name:
                continue
            handler = getattr(self, f"_tool_{name}", None)
            if handler is None:
                logger.warning("内部工具处理器缺失: %s（跳过）", name)
                continue
            self._tool_handlers[name] = handler
            self._tool_schemas[name] = tc.get("arguments") or {}

    def _tool_web_query(self, args: Dict[str, Any]) -> str:
        """联网检索（复用 WebFetchGateway：限流/去重/缓存/预算）"""
        from common.L3_0_base.models_cognitive.web_fetcher.gateway import WebFetchGateway
        gw = WebFetchGateway.get_instance()
        if gw is None:
            return "联网不可用（网关未初始化）"
        res = gw.fetch(args.get("query", ""))
        if not isinstance(res, dict):
            return "联网无结果"
        text = res.get("summary") or res.get("text") or str(res)
        return f"联网检索：{str(text)[:_DEFAULT_MAX_TOOL_LEN]}"

    def _tool_memory_query(self, args: Dict[str, Any]) -> str:
        """记忆检索（复用 MemorySystem.search_memories）"""
        from common.L3_0_base.models_cognitive.recursive_cognition.memory import MemorySystem
        ms = MemorySystem()
        items = ms.search_memories(
            args.get("query", ""),
            memory_type=args.get("memory_type") or None,
        )
        if not items:
            return "记忆检索：无相关记忆"
        lines = [f"- {it.content}" for it in items[:_DEFAULT_MAX_TOOL_LEN // 60]]
        return "记忆检索：\n" + "\n".join(lines)

    def _tool_consciousness_metrics(self, args: Dict[str, Any]) -> str:
        """全局意识空间度量（复用 ConsciousnessRegistry.global_metrics）"""
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        reg = ConsciousnessRegistry.get_instance()
        if reg is None or reg.global_space is None:
            return "意识度量：注册中心不可用"
        m = reg.global_metrics()
        return ("意识度量：coherence=%.4f entropy=%.4f purity=%.4f 概念数=%d 投影=%d"
                % (m.get("coherence", -1), m.get("entropy", -1),
                   m.get("purity", -1), m.get("concept_count", 0),
                   m.get("member_count", 0)))

    def _tool_token_meter_report(self, args: Dict[str, Any]) -> str:
        """词元用量报告（复用 TokenMeter）"""
        from common.L2_0_tools.token_meter import TokenMeter
        tm = TokenMeter.get_instance(data_dir=_DEFAULT_TOKEN_DIR)
        r = tm.get_usage_report()
        return ("词元用量：总计=%d (%.4f GB) 输入=%d 输出=%d 记录数=%d"
                % (r.get("total_tokens", 0), r.get("total_gb", 0.0),
                   r.get("prompt_tokens", 0), r.get("completion_tokens", 0),
                   r.get("entries", 0)))

    # ── 外部 MCP server 接入（stdio JSON-RPC 2.0）──

    def _spawn_client(self, server_cfg: Dict[str, Any]) -> subprocess.Popen:
        cmd = server_cfg.get("command", [])
        if isinstance(cmd, str):
            cmd = cmd.split()
        env = dict(os.environ)
        py_path = server_cfg.get("python_path", "")
        if py_path:
            env["PYTHONPATH"] = os.pathsep.join(
                [py_path, env.get("PYTHONPATH", "")])
        return subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
            env=env, cwd=server_cfg.get("cwd") or _ROOT,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )

    def _rpc(self, proc: subprocess.Popen, method: str,
             params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._msg_seq += 1
        req = {"jsonrpc": "2.0", "id": self._msg_seq, "method": method}
        if params is not None:
            req["params"] = params
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("MCP server 无响应（连接已断开）")
        resp = json.loads(line)
        if resp.get("error"):
            raise RuntimeError(str(resp["error"]))
        return resp.get("result", {})

    def _connect_external_servers(self) -> None:
        for sc in self._external_cfg:
            key = sc.get("server_key", "")
            if not key or not sc.get("enabled", True):
                continue
            try:
                proc = self._spawn_client(sc)
                # initialize 握手（部分轻量 MCP server 不实现 → 宽容跳过，兼容标准与轻量两类）
                try:
                    self._rpc(proc, "initialize", {
                        "protocolVersion": _MCP_PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "tiandao-mcp-hub",
                                       "version": "1.0"},
                    })
                except Exception as e:
                    logger.warning("_connect_external_servers 执行失败: %s", e)
                result = self._rpc(proc, "tools/list")
                tools = result.get("tools", []) or []
                tool_names = []
                for t in tools:
                    name = t.get("name", "")
                    if not name:
                        continue
                    tool_names.append(name)
                    if name not in self._tool_handlers:
                        self._tool_handlers[name] = partial(
                            self._call_external, key, name)
                        self._tool_schemas[name] = t.get("inputSchema", {})
                self._external_servers[key] = {
                    "ok": True, "proc": proc, "tools": tool_names,
                }
                logger.info("外部 MCP server[%s] 接入: %d 工具 %s",
                            key, len(tool_names), tool_names)
            except Exception as e:
                self._external_servers[key] = {
                    "ok": False, "tools": [], "error": f"{type(e).__name__}: {e}",
                }
                logger.warning("外部 MCP server[%s] 接入失败（跳过）: %s", key, e)

    def _call_external(self, server_key: str, tool_name: str,
                       args: Dict[str, Any]) -> str:
        info = self._external_servers.get(server_key)
        if not info or not info.get("ok"):
            raise RuntimeError(f"外部 server[{server_key}] 不可用")
        result = self._rpc(info["proc"], "tools/call", {
            "name": tool_name, "arguments": args,
        })
        content = result.get("content", []) or []
        texts = [c.get("text", "") for c in content
                 if isinstance(c, dict) and c.get("type") == "text"]
        return " ".join(texts)[:_DEFAULT_MAX_TOOL_LEN] or "工具返回空"

    # ── 调用入口（白名单 + schema 校验 + 节流 + 计量）──

    @staticmethod
    def _validate_args(schema: Dict[str, Any], args: Dict[str, Any]) -> Optional[str]:
        if not schema:
            return None
        props = schema.get("properties", {})
        required = schema.get("required", []) or []
        for k in required:
            if k not in args or args.get(k) in (None, ""):
                return f"缺少必填参数: {k}"
        for k, v in args.items():
            if k not in props:
                return f"未知参数: {k}"
            ptype = props[k].get("type", "")
            if ptype == "string" and not isinstance(v, str):
                return f"参数 {k} 应为 string"
            if ptype == "integer" and not isinstance(v, int):
                return f"参数 {k} 应为 integer"
            if ptype == "number" and not isinstance(v, (int, float)):
                return f"参数 {k} 应为 number"
        return None

    def invoke(self, tool_name: str,
               arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """调用工具（白名单 + 校验 + 节流 + TokenMeter 计量 + 统计）"""
        args = arguments or {}
        if tool_name not in self._tool_handlers:
            return {"ok": False, "tool": tool_name,
                    "error": f"工具未注册（白名单外）: {tool_name}"}
        # [P834] 运行时禁用检查（getattr 兜底：管理态未初始化时行为不变）
        if not getattr(self, "_tool_enabled", {}).get(tool_name, True):
            return {"ok": False, "tool": tool_name,
                    "error": f"工具已禁用（mcp_admin）: {tool_name}"}
        err = self._validate_args(self._tool_schemas.get(tool_name, {}), args)
        if err:
            return {"ok": False, "tool": tool_name, "error": err}
        now = time.time()
        # [P834] per-tool 节流优先，缺省回退全局 self._rate_limit
        rate_limit = getattr(self, "_tool_rate_limits", {}).get(
            tool_name, self._rate_limit)
        elapsed = now - self._last_call.get(tool_name, 0.0)
        if elapsed < rate_limit:
            return {"ok": False, "tool": tool_name,
                    "error": f"调用节流中（{(rate_limit - elapsed):.1f}s 后重试）"}
        try:
            result = self._tool_handlers[tool_name](args)
            self._last_call[tool_name] = now
            self._record_stats(tool_name, ok=True)
            self._meter(tool_name)
            return {"ok": True, "tool": tool_name, "result": str(result)}
        except Exception as e:
            self._record_stats(tool_name, ok=False)
            logger.warning("工具[%s]调用失败: %s", tool_name, e)
            return {"ok": False, "tool": tool_name,
                    "error": f"{type(e).__name__}: {e}"}

    def maybe_invoke(self, perception: Any) -> Optional[Dict[str, Any]]:
        """从感知意图提取工具请求并调用，结果写 perception['_hud']['tool_hint']

        触发方式：
          - perception["_tool_request"] = {"tool": "...", "arguments": {...}}
          - 文本 "@工具名 参数..."（显式工具意图，类比"看视频/打开电子书"意图驱动）
        无工具意图 / 网关不可用 → 返回 None（L8 静默，不干扰原链路）。
        """
        if not isinstance(perception, dict) or not self.ok:
            return None
        req = perception.get("_tool_request")
        if not isinstance(req, dict):
            text = perception.get("_input_text") or ""
            m = re.match(r"^\s*@([A-Za-z_]\w*)\s*(.*)$", text, re.S)
            if not m:
                return None
            arg_text = m.group(2).strip()
            req = {"tool": m.group(1),
                   "arguments": {"query": arg_text} if arg_text else {}}
        tool = req.get("tool", "")
        res = self.invoke(tool, req.get("arguments") or {})
        # [P3-C1 联动断点修复] 工具调用审计日志落盘（前端暂未渲染 tool_hint
        # 时，工具行为可经 logs/mcp_tools.jsonl 审计）
        try:
            _audit = {
                "ts": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
                "tool": tool,
                "ok": bool(res.get("ok")),
                "result_head": str(res.get("result", ""))[:200],
                "error": str(res.get("error", ""))[:200],
            }
            _log_dir = os.path.join(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.abspath(__file__)))))), "logs")
            os.makedirs(_log_dir, exist_ok=True)
            with open(os.path.join(_log_dir, "mcp_tools.jsonl"), "a",
                      encoding="utf-8") as _f:
                _f.write(__import__("json").dumps(
                    _audit, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("maybe_invoke 执行失败: %s", e)
        if "tool" in res and (res.get("ok") or res.get("error")):
            hud = perception.setdefault("_hud", {})
            if res.get("ok"):
                hud["tool_hint"] = f"工具[{tool}]结果: {res['result']}"
            else:
                hud["tool_hint"] = None
                hud["tool_error"] = str(res.get("error", ""))[:200]
        return res

    def _record_stats(self, tool_name: str, ok: bool) -> None:
        st = self._call_stats.setdefault(
            tool_name, {"calls": 0, "ok": 0, "fail": 0, "last_ok": None, "last_error": None})
        st["calls"] += 1
        if ok:
            st["ok"] += 1
            st["last_ok"] = time.time()
        else:
            st["fail"] += 1

    def _meter(self, tool_name: str) -> None:
        try:
            from common.L2_0_tools.token_meter import TokenMeter
            tm = TokenMeter.get_instance(data_dir=_DEFAULT_TOKEN_DIR)
            tm.record_usage(prompt_tokens=1, completion_tokens=1,
                            context="mcp_tool", metadata={"tool": tool_name})
        except Exception as e:
            logger.debug("TokenMeter 计量失败(降级): %s", e)

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "MCPHub (Phase 9-MCP)",
            "ok": self.ok,
            "enabled": self.enabled,
            "failed_reason": self.failed_reason,
            "tool_count": len(self._tool_handlers),
            "tools": sorted(self._tool_handlers.keys()),
            "external_servers": {
                k: {"ok": v.get("ok"), "tools": v.get("tools", []),
                    "error": v.get("error")}
                for k, v in self._external_servers.items()
            },
            "discovered_servers": (  # [P838] 自动发现层报告
                self._discovery_report()
                if hasattr(self, "_discovery_report") else {}),
            "call_stats": dict(self._call_stats),
        }


__all__ = ["MCPHub"]
