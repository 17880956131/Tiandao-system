# -*- coding: utf-8 -*-
"""mcp_hub_admin_mixin.py — P834 MCPHub 运行时管理接口 Mixin。

把 MCPHub 的运行时自管能力收敛为 Mixin（P168 扩展范式）：
工具启停 / 节流调整 / 外部 server 重连 / 审计日志查询，并以
``_tool_mcp_admin`` 作为 MCP internal 自举入口，供本地模型经
标准协议 ``MCPHub.invoke()`` 调用并拿到结构化 JSON 结果。

设计约束（P145/P168/P363）：
  - 纯 Mixin 挂接 MCPHub，不新建独立模块、不碰 maybe_invoke 审计内联
    逻辑、不重构 _connect_external_servers 核心；外部重连复用
    self._spawn_client / self._rpc / self._call_external；
  - 全部方法 L8 降级：异常不外抛，一律返回结构化 dict（ok/error）；
  - 保护名单 protected_tools 从配置 mcp.admin 读（默认 mcp_admin /
    web_query / memory_query），保护内工具禁止 disable——防模型把管理
    通道与核心工具自我锁死；启停不改变 _tool_handlers 成员资格
    （白名单语义不变）；
  - refresh_external：新连接全程在临时变量构建，全部成功才落位并
    terminate 旧 proc（P491 防孤儿），失败保留旧连接不崩；
  - [P838] 本文件被 MCPHubDiscoveryMixin 扩展：新增 discover/rescan/trust/
    untrust/list_discovered 五个管理动作（分发到发现层），_split_handler
    增识 _call_discovered_external 外部处理器。

作者：徐源泽 + AI 辅助；生成日期：2026-10-20；
工具来源：豆包（生成模型版本不可见，如实标注，不编造模型名）；
AI 代理标识：本文件由 AI 代理按 P168 Mixin 扩展范式生成。
"""
from __future__ import annotations

import json
import logging
import os
import time
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("MCPHub")

_DEFAULT_PROTECTED = ["mcp_admin", "web_query", "memory_query"]
_DEFAULT_RL_MIN = 0.1
_DEFAULT_RL_MAX = 300.0
_DEFAULT_AUDIT_MAX = 200
_TAIL_BYTES = 1024 * 1024  # query_audit 尾读上限（≈1MB，防大文件全量加载）


class MCPHubAdminMixin:
    """MCPHub 运行时管理 Mixin（P834）。"""

    _ADMIN_ACTIONS = ("list", "status", "enable", "disable",
                      "refresh", "set_rate_limit", "audit",
                      # [P838] 自动发现层动作（MCPHubDiscoveryMixin）
                      "discover", "rescan", "trust", "untrust",
                      "list_discovered")

    # ── 初始化（MCPHub._on_init 尾部调用一次）──

    def _admin_post_init(self, cfg: Dict[str, Any]) -> None:
        """从 mcp.admin 段初始化管理态（白名单内工具默认全部启用）。"""
        admin_cfg = dict(cfg.get("admin", {}) or {})
        self._admin_cfg: Dict[str, Any] = admin_cfg
        self._tool_enabled: Dict[str, bool] = {}
        for name in getattr(self, "_tool_handlers", {}) or {}:
            self._tool_enabled[name] = True
        self._tool_rate_limits: Dict[str, float] = {}
        self._admin_protected: List[str] = [
            str(x) for x in (admin_cfg.get("protected_tools")
                             or _DEFAULT_PROTECTED)]
        self._rate_limit_min = float(
            admin_cfg.get("rate_limit_min", _DEFAULT_RL_MIN))
        self._rate_limit_max = float(
            admin_cfg.get("rate_limit_max", _DEFAULT_RL_MAX))
        self._audit_max_lines = int(
            admin_cfg.get("audit_max_lines", _DEFAULT_AUDIT_MAX))

    # ── 审计日志（复用 maybe_invoke 同一 JSONL 通道）──

    def _admin_audit_path(self) -> str:
        """logs/mcp_tools.jsonl：5×dirname(本文件)→项目根（与
        maybe_invoke 派生一致——本文件与 mcp_hub.py 同目录）。"""
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
        return os.path.join(root, "logs", "mcp_tools.jsonl")

    def _admin_audit(self, entry: Dict[str, Any]) -> None:
        """管理动作写审计 JSONL（异常静默，不影响管理主链路）。"""
        try:
            line = {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "tool": "mcp_admin",
                "ok": bool(entry.get("ok")),
                "result_head": str(entry.get("result_head", ""))[:200],
                "error": str(entry.get("error", ""))[:200],
                "action": str(entry.get("action", ""))[:40],
                "target": str(entry.get("target", ""))[:100],
            }
            path = self._admin_audit_path()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False,
                                   default=str) + "\n")
        except Exception as e:  # noqa: BLE001 — L8 审计失败静默
            logger.warning("_admin_audit 执行失败: %s", e)

    # ── 工具清单 / 单工具状态 ──

    @staticmethod
    def _split_handler(handler: Any) -> Tuple[str, str]:
        """外部工具 = partial(self._call_external, key, name) 或
        partial(self._call_discovered_external, key, name)（[P838]）→
        (type, server_key)；其余一律视为 internal。"""
        if isinstance(handler, partial):
            fname = getattr(getattr(handler, "func", None), "__name__", "")
            if fname in ("_call_external", "_call_discovered_external"):
                args = getattr(handler, "args", ()) or ()
                return "external", (str(args[0]) if args else "")
        return "internal", ""

    def _tool_description(self, name: str) -> str:
        """从 tools 配置段查 description（外部工具无配置描述→空串）。"""
        for tc in getattr(self, "_tools_cfg", []) or []:
            if tc.get("name") == name:
                return str(tc.get("description", "") or "")[:200]
        return ""

    def list_tools(self) -> Dict[str, Any]:
        """运行时工具清单 + 限流/保护名单/外部 server 状态（结构化）。"""
        try:
            handlers = getattr(self, "_tool_handlers", {}) or {}
            schemas = getattr(self, "_tool_schemas", {}) or {}
            stats = getattr(self, "_call_stats", {}) or {}
            ext_servers = getattr(self, "_external_servers", {}) or {}
            enabled_map = getattr(self, "_tool_enabled", {}) or {}
            tools_out = []
            for name in sorted(handlers.keys()):
                ttype, server_key = self._split_handler(handlers[name])
                st = stats.get(name) or {}
                sch = schemas.get(name) or {}
                item = {
                    "name": name,
                    "type": ttype,
                    "enabled": enabled_map.get(name, True),
                    "calls": st.get("calls", 0),
                    "ok": st.get("ok", 0),
                    "fail": st.get("fail", 0),
                    "last_ok": st.get("last_ok"),
                    "last_error": st.get("last_error"),
                    "description": self._tool_description(name),
                    "required": list(sch.get("required") or []),
                }
                if ttype == "external":
                    item["server_key"] = server_key
                tools_out.append(item)
            return {
                "ok": True,
                "tools": tools_out,
                "rate_limit_seconds": getattr(self, "_rate_limit", None),
                "tool_rate_limits": dict(
                    getattr(self, "_tool_rate_limits", {}) or {}),
                "protected_tools": list(
                    getattr(self, "_admin_protected", []) or []),
                "external_servers": {
                    k: {"ok": v.get("ok"), "tools": v.get("tools", []),
                        "error": v.get("error")}
                    for k, v in ext_servers.items()
                },
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def tool_status(self, name: str) -> Dict[str, Any]:
        """单工具详细状态：完整 schema / 生效节流 / enabled / stats / 来源。"""
        try:
            handlers = getattr(self, "_tool_handlers", {}) or {}
            if name not in handlers:
                return {"ok": False, "tool": name,
                        "error": f"工具未注册（白名单外）: {name}"}
            ttype, server_key = self._split_handler(handlers[name])
            stats = getattr(self, "_call_stats", {}) or {}
            eff_rl = (getattr(self, "_tool_rate_limits", {}) or {}).get(
                name, getattr(self, "_rate_limit", None))
            return {
                "ok": True,
                "tool": name,
                "type": ttype,
                "server_key": server_key,
                "enabled": (getattr(self, "_tool_enabled", {}) or {})
                .get(name, True),
                "protected": name in (
                    getattr(self, "_admin_protected", []) or []),
                "rate_limit_seconds": eff_rl,
                "stats": stats.get(name) or {
                    "calls": 0, "ok": 0, "fail": 0,
                    "last_ok": None, "last_error": None},
                "schema": getattr(self, "_tool_schemas", {}).get(name, {}),
                "description": self._tool_description(name),
            }
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # ── 运行时启停 ──

    def enable_tool(self, name: str) -> Dict[str, Any]:
        """运行时启用工具（不改 _tool_handlers 成员资格）。"""
        return self._set_tool_enabled(name, True)

    def disable_tool(self, name: str) -> Dict[str, Any]:
        """运行时禁用工具（保护名单内拒绝——防模型自我锁死）。"""
        return self._set_tool_enabled(name, False)

    def _set_tool_enabled(self, name: str, enabled: bool) -> Dict[str, Any]:
        """启停落地：仅翻 _tool_enabled 布尔位，白名单语义不变。"""
        action = "enable" if enabled else "disable"
        try:
            handlers = getattr(self, "_tool_handlers", {}) or {}
            if name not in handlers:
                res = {"ok": False, "tool": name,
                       "error": f"未注册的工具，拒绝操作: {name}"}
                self._admin_audit({"ok": False, "action": action,
                                   "target": name,
                                   "error": res["error"]})
                return res
            if not enabled and name in (
                    getattr(self, "_admin_protected", []) or []):
                res = {"ok": False, "tool": name,
                       "error": f"保护名单内工具，禁止禁用"
                                f"（防模型自我锁死）: {name}"}
                self._admin_audit({"ok": False, "action": action,
                                   "target": name,
                                   "error": res["error"]})
                return res
            enabled_map = getattr(self, "_tool_enabled", None)
            if not isinstance(enabled_map, dict):
                enabled_map = {}
                self._tool_enabled = enabled_map
            enabled_map[name] = enabled
            res = {"ok": True, "tool": name, "enabled": enabled}
            self._admin_audit({
                "ok": True, "action": action, "target": name,
                "result_head": f"enabled={enabled}"})
            return res
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "tool": name,
                    "error": f"{type(e).__name__}: {e}"}

    # ── 节流调整 ──

    def set_rate_limit(self, name: str, seconds: float) -> Dict[str, Any]:
        """调整节流：name='*'/'global' 改全局；否则 per-tool
        （invoke 优先读 per-tool，缺省回退全局）。越界非法值不落盘。"""
        try:
            try:
                sec = float(seconds)
            except (TypeError, ValueError) as e:
                logger.warning("set_rate_limit 执行失败: %s", e)
                return {"ok": False, "tool": name,
                        "error": f"seconds 非数字: {seconds!r}"}
            lo = getattr(self, "_rate_limit_min", _DEFAULT_RL_MIN)
            hi = getattr(self, "_rate_limit_max", _DEFAULT_RL_MAX)
            if sec < lo or sec > hi:
                return {"ok": False, "tool": name,
                        "error": f"seconds={sec} 越界"
                                 f"（需 {lo} <= seconds <= {hi}）"}
            if name in ("*", "global"):
                self._rate_limit = sec
                res = {"ok": True, "scope": "global",
                       "rate_limit_seconds": sec}
            else:
                handlers = getattr(self, "_tool_handlers", {}) or {}
                if name not in handlers:
                    return {"ok": False, "tool": name,
                            "error": f"未注册的工具，拒绝设置节流: {name}"}
                per = getattr(self, "_tool_rate_limits", None)
                if not isinstance(per, dict):
                    per = {}
                    self._tool_rate_limits = per
                per[name] = sec
                res = {"ok": True, "scope": "tool", "tool": name,
                       "rate_limit_seconds": sec}
            self._admin_audit({"ok": True, "action": "set_rate_limit",
                               "target": name,
                               "result_head": f"{sec}s"})
            return res
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # ── 外部 server 运行时重连 ──

    def refresh_external(self, server_key: str) -> Dict[str, Any]:
        """重连单个外部 MCP server：新连接全部成功才替换旧连接并
        terminate 旧 proc（P491 防孤儿）；失败保留旧连接，不崩。"""
        try:
            cfg = None
            for sc in getattr(self, "_external_cfg", []) or []:
                if sc.get("server_key") == server_key:
                    cfg = sc
                    break
            if cfg is None:
                res = {"ok": False, "server_key": server_key,
                       "error": f"配置中不存在的外部 server: {server_key}"}
                self._admin_audit({"ok": False, "action": "refresh",
                                   "target": server_key,
                                   "error": res["error"]})
                return res
            old = (getattr(self, "_external_servers", {}) or {}) \
                .get(server_key)
            # 新连接全程在临时变量构建，成功才落位（失败保留旧连接）
            proc: Optional[Any] = None
            new_handlers: Dict[str, Any] = {}
            new_schemas: Dict[str, Any] = {}
            tool_names: List[str] = []
            try:
                proc = self._spawn_client(cfg)
                # initialize 握手宽容跳过（与 _connect_external_servers 同）
                try:
                    self._rpc(proc, "initialize", {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "tiandao-mcp-hub",
                                       "version": "1.0"},
                    })
                except Exception as e:  # noqa: BLE001 — 轻量 server 无握手
                    logger.warning("refresh_external 执行失败: %s", e)
                result = self._rpc(proc, "tools/list")
                for t in result.get("tools", []) or []:
                    tname = t.get("name", "")
                    if not tname:
                        continue
                    tool_names.append(tname)
                    new_handlers[tname] = partial(
                        self._call_external, server_key, tname)
                    new_schemas[tname] = t.get("inputSchema", {})
            except Exception as e:
                if proc is not None:
                    try:
                        proc.kill()  # 半成品 proc 立即回收，防孤儿
                    except Exception as e:  # noqa: BLE001
                        logger.warning("refresh_external 执行失败: %s", e)
                res = {"ok": False, "server_key": server_key,
                       "error": f"{type(e).__name__}: {e}",
                       "old_connection_kept": old is not None}
                self._admin_audit({"ok": False, "action": "refresh",
                                   "target": server_key,
                                   "error": res["error"]})
                return res
            # 全部成功 → 替换注册表 + 外部工具默认启用。
            # 撞名跳过（与 _connect_external_servers 同语义：内部/既有工具
            # 优先，外部同名工具不覆盖——保护白名单与保护名单不被外部
            # server 劫持；撞名工具刷新后仍指原内部实现，为设计内行为）
            handlers = getattr(self, "_tool_handlers", {})
            schemas = getattr(self, "_tool_schemas", {})
            enabled_map = getattr(self, "_tool_enabled", None)
            for tname in tool_names:
                if tname in handlers:
                    continue
                handlers[tname] = new_handlers[tname]
                schemas[tname] = new_schemas[tname]
                if isinstance(enabled_map, dict):
                    enabled_map[tname] = True
            old_proc = old.get("proc") if old else None
            getattr(self, "_external_servers", {})[server_key] = {
                "ok": True, "proc": proc, "tools": tool_names}
            if old_proc is not None:
                try:
                    old_proc.terminate()  # 旧连接终止，防孤儿进程
                except Exception as e:  # noqa: BLE001
                    logger.warning("refresh_external 执行失败: %s", e)
            res = {"ok": True, "server_key": server_key,
                   "tools": tool_names, "replaced_old": old is not None}
            self._admin_audit({"ok": True, "action": "refresh",
                               "target": server_key,
                               "result_head": f"{len(tool_names)} 工具"})
            return res
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "server_key": server_key,
                    "error": f"{type(e).__name__}: {e}"}

    # ── 审计日志查询（尾向前）──

    def _tail_lines(self, path: str,
                    max_bytes: int = _TAIL_BYTES) -> List[str]:
        """从文件尾部读最多 max_bytes（防大 JSONL 全量加载）；
        仅当确实从文件中间截断时，丢弃首行半截。"""
        if not os.path.exists(path):
            return []
        size = os.path.getsize(path)
        if size == 0:
            return []
        read_bytes = min(size, max_bytes)
        with open(path, "rb") as f:
            f.seek(size - read_bytes)
            chunk = f.read(read_bytes)
        text = chunk.decode("utf-8", errors="replace")
        if read_bytes < size:  # 真截断：首行是半截，丢弃
            nl = text.find("\n")
            if nl >= 0:
                text = text[nl + 1:]
        return [ln for ln in text.split("\n") if ln.strip()]

    def query_audit(self, limit: int = 20, tool: Optional[str] = None,
                    ok: Optional[bool] = None) -> Dict[str, Any]:
        """按 tool/ok 过滤读审计 JSONL（尾向前，最多
        min(limit, audit_max_lines) 条；坏 JSON 行跳过并计数）。"""
        try:
            path = self._admin_audit_path()
            if not os.path.exists(path):
                return {"ok": True, "entries": [], "total": 0,
                        "note": "日志不存在（尚无工具调用）"}
            want = min(int(limit) if limit else 20,
                       getattr(self, "_audit_max_lines",
                               _DEFAULT_AUDIT_MAX))
            entries: List[Dict[str, Any]] = []
            skipped = 0
            for line in reversed(self._tail_lines(path)):  # 最新在前
                try:
                    rec = json.loads(line)
                except Exception as e:  # noqa: BLE001 — 坏行跳过
                    logger.warning("query_audit 执行失败: %s", e)
                    skipped += 1
                    continue
                if not isinstance(rec, dict):
                    skipped += 1
                    continue
                if tool and rec.get("tool") != tool:
                    continue
                if ok is not None and bool(rec.get("ok")) != bool(ok):
                    continue
                entries.append(rec)
                if len(entries) >= want:
                    break
            return {"ok": True, "entries": entries,
                    "total": len(entries),
                    "filtered": {"tool": tool, "ok": ok},
                    "limit": want, "skipped_bad_lines": skipped}
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # ── MCP internal 自举入口 ──

    def _tool_mcp_admin(self, args: Dict[str, Any]) -> str:
        """MCP internal 工具：运行时管理标准协议入口。

        args:
          action（必填枚举 list/status/enable/disable/refresh/
                 set_rate_limit/audit/discover/rescan/trust/untrust/
                 list_discovered）；
          tool=enable/disable/status/set_rate_limit 目标 + audit 过滤；
          server_key=refresh/trust/untrust 目标；seconds=set_rate_limit 秒数；
          limit=audit 条数（默认20）；ok=audit 布尔过滤。
          [P838] discover=全量自动发现；rescan=增量活性重探；trust/untrust=
          发现服务信任闸门（server_key 指定）；list_discovered=发现清单。
        未知 action 抛 ValueError（invoke 统一包装 ok=False，与
        mobile_governance 同语义）。
        """
        action = str(args.get("action", "") or "").strip()
        if action not in self._ADMIN_ACTIONS:
            raise ValueError(f"unknown action: {action}")
        tool = str(args.get("tool", "") or "").strip()
        if action == "list":
            data: Dict[str, Any] = self.list_tools()
        elif action == "status":
            data = self.tool_status(tool)
        elif action == "enable":
            data = self.enable_tool(tool)
        elif action == "disable":
            data = self.disable_tool(tool)
        elif action == "refresh":
            data = self.refresh_external(
                str(args.get("server_key", "") or ""))
        elif action == "set_rate_limit":
            data = self.set_rate_limit(tool, args.get("seconds", 0.0))
        elif action == "discover":  # [P838] 全量自动发现
            data = self.discover()
        elif action == "rescan":    # [P838] 增量活性重探
            data = self.rescan()
        elif action == "trust":     # [P838] 信任闸门（放行）
            data = self.trust(str(args.get("server_key", "") or ""))
        elif action == "untrust":  # [P838] 信任闸门（收回）
            data = self.untrust(str(args.get("server_key", "") or ""))
        elif action == "list_discovered":  # [P838] 发现清单
            data = self.list_discovered()
        else:  # audit
            try:
                limit = int(args.get("limit", 20))
            except (TypeError, ValueError) as e:
                logger.warning("_tool_mcp_admin 执行失败: %s", e)
                limit = 20
            data = self.query_audit(limit=limit, tool=tool or None,
                                    ok=args.get("ok", None))
        return json.dumps(data, ensure_ascii=False, default=str)


__all__ = ["MCPHubAdminMixin"]
