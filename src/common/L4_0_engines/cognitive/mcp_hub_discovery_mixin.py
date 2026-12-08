# -*- coding: utf-8 -*-
"""mcp_hub_discovery_mixin.py — P838 MCPHub 自动发现层 Mixin。

把外部 MCP server 接入从"人工写死 external_servers"升级为"活的触手"：自动
发现（只扫本机回环 + RFC1918 家庭局域网，绝不扫外网）→ 自适应握手（换行
分隔 JSON-RPC 2.0，与既有 stdio _rpc 同帧格式）→ 信任闸门（默认未信任，
trust / discovery.trusted_keys 放行）→ 动态注册。设计约束（P145/P168/P363）：
纯 Mixin 挂接 MCPHub，不新建独立模块；stdio 握手复用 self._spawn_client/_rpc/
_call_external；TCP 为新增换行帧客户端；安全边界写死：仅 127/8、10/8、
172.16/12、192.168/16，其余一律跳过，绝不扫公网（对应用户硬约束：外网连不
上）；发现服务默认 trusted=False，未信任 invoke 直接返回拒绝文本，trust 才
放行；工具撞名一律跳过（内部优先，同 _connect_external_servers 语义）；全部
方法 L8 降级返回结构化 dict；周期自动 rescan 不实现（MCPHub 无生命周期循
环）——TODO 记录。

作者：徐源泽 + AI 辅助；生成日期：2026-10-20；
工具来源：豆包（生成模型版本不可见，如实标注，不编造模型名）；
AI 代理标识：本文件由 AI 代理按 P168 Mixin 扩展范式生成。
"""
from __future__ import annotations

import json
import logging
import os
import re
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("MCPHub")
_DISCO_PROTOCOL_VERSION = "2024-11-05"
_DISCO_DEFAULT_PORTS = [3000, 5000, 8000, 8080, 8090, 9000]
_DISCO_MAX_RESULT_LEN = 1200   # 与 mcp_hub._DEFAULT_MAX_TOOL_LEN 同量级
_DISCO_VENV_DIR = os.path.join("src", "systems")  # 项目网关扫描根（相对项目根）


class MCPHubDiscoveryMixin:
    """MCPHub 自动发现层 Mixin（P838）。"""

    def _discovery_post_init(self, cfg: Dict[str, Any]) -> None:
        """从 mcp.discovery 段初始化发现态；discover_on_start=true 时自动 discover。"""
        try:
            dcfg: Dict[str, Any] = dict(cfg.get("discovery", {}) or {})
            self._disco_cfg: Dict[str, Any] = dcfg
            self._discovered_servers: Dict[str, Dict[str, Any]] = {}
            self._disco_enabled = bool(dcfg.get("enabled", True))
            self._disco_scope: List[str] = [str(s) for s in (dcfg.get("scope") or ["loopback", "lan"])]
            self._disco_ports_lb: List[int] = [int(p) for p in (dcfg.get("loopback_ports") or _DISCO_DEFAULT_PORTS)]
            self._disco_ports_lan: List[int] = [int(p) for p in (dcfg.get("lan_ports") or self._disco_ports_lb)]
            self._disco_lan_max_hosts = int(dcfg.get("lan_max_hosts", 32))
            _ms = float(dcfg.get("connect_timeout_ms", 300))
            self._disco_timeout = max(200.0, min(500.0, _ms)) / 1000.0
            self._disco_max_workers = int(dcfg.get("max_concurrency", 32))
            self._disco_trusted_keys: List[str] = [str(k) for k in (dcfg.get("trusted_keys") or [])]
            self._disco_max_candidates = int(dcfg.get("max_candidates", 50))
            self._disco_rescan_interval = float(dcfg.get("rescan_interval_seconds", 300))
            # TODO(P838): 周期自动 rescan 未实现（MCPHub 无生命周期循环），暂仅记录。
            if self._disco_enabled and bool(dcfg.get("discover_on_start", False)):
                self.discover()
        except Exception as e:  # noqa: BLE001 — L8 发现态初始化失败不崩主链路
            logger.warning("MCPHub 发现态初始化失败（L8 降级）: %s", e)

    @staticmethod
    def _disco_root() -> str:
        """5×dirname(本文件)→项目根（与 mcp_hub.py / admin mixin 派生一致）。"""
        root = os.path.abspath(__file__)
        for _ in range(5):
            root = os.path.dirname(root)
        return root

    @staticmethod
    def _is_rfc1918(ip: str) -> bool:
        """私有段判定：仅 127/8、10/8、172.16/12、192.168/16；其余（公网/外网）写死禁止探测。"""
        parts = str(ip).split(".")
        if len(parts) != 4:
            return False
        try:
            o = [int(p) for p in parts]
        except ValueError as e:
            logger.warning("_is_rfc1918 执行失败: %s", e)
            return False
        if any(x < 0 or x > 255 for x in o):
            return False
        return (o[0] == 127 or o[0] == 10
                or (o[0] == 172 and 16 <= o[1] <= 31)
                or (o[0] == 192 and o[1] == 168))  # 公网一律禁止

    def _lan_ips_ipconfig(self) -> List[str]:
        """备用：subprocess 解析 ipconfig 抓 IPv4（gethostbyname_ex 失败时用）。"""
        try:
            out = subprocess.run(["ipconfig"], capture_output=True,
                                 timeout=5, encoding="utf-8", errors="replace")
            return re.findall(r"IPv4[^\d]*(\d+\.\d+\.\d+\.\d+)", out.stdout or "")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_lan_ips_ipconfig 执行失败: %s", e)
            return []

    def _lan_hosts(self) -> List[str]:
        """从本机网卡 IP 推导 /24 子网主机清单（上限 lan_max_hosts；仅 RFC1918，跳过 127.x）。"""
        try:
            _, _, ips = socket.gethostbyname_ex(socket.gethostname())
        except Exception as e:  # noqa: BLE001 — L8 降级 ipconfig
            logger.debug("_lan_hosts 执行失败: %s", e)
            ips = []
        ips = list(ips or [])
        if not ips:
            ips = self._lan_ips_ipconfig()
        hosts: List[str] = []
        seen = set()
        for ip in ips:
            if not self._is_rfc1918(ip):
                continue  # 非 RFC1918 写死跳过——绝不扫外网
            parts = str(ip).split(".")
            if parts[0] == "127":
                continue  # 回环归 loopback 源
            subnet = ".".join(parts[:3])
            for i in range(1, self._disco_lan_max_hosts + 1):
                h = f"{subnet}.{i}"
                if h not in seen:
                    seen.add(h)
                    hosts.append(h)
        return hosts

    def _scan_gateway_modules(self) -> List[str]:
        """递归扫 src/systems 下 mcp_gateway.py → 模块路径（…/tianwang/mcp_gateway.py → systems.tianwang.mcp_gateway）。"""
        sys_dir = os.path.join(self._disco_root(), *_DISCO_VENV_DIR.split("/"))
        found: List[str] = []
        if not os.path.isdir(sys_dir):
            return found
        src_root = os.path.join(self._disco_root(), "src")
        for dirpath, _dirs, filenames in os.walk(sys_dir):
            if "mcp_gateway.py" not in filenames:
                continue
            rel = os.path.relpath(os.path.join(dirpath, "mcp_gateway.py"), src_root)
            found.append(rel.replace(os.sep, ".")[:-3])  # 去 .py 后缀
        return found

    def _gateway_in_external_cfg(self, module: str) -> bool:
        """与配置 external_servers 已有项重复则跳过（tianwang_mcp 已在配置）。"""
        for sc in getattr(self, "_external_cfg", []) or []:
            cmd = sc.get("command", [])
            if isinstance(cmd, list) and module in [str(c) for c in cmd]:
                return True
        return False

    def _scan_venv_packages(self) -> None:
        """.venv site-packages 目录名含 'mcp' 的包 → 仅候选报告（source=venv），不自动握手。"""
        try:
            sp = os.path.join(self._disco_root(), ".venv", "Lib", "site-packages")
            if not os.path.isdir(sp):
                return
            now = time.time()
            for name in os.listdir(sp):
                if "mcp" not in name.lower():
                    continue
                if name.endswith((".dist-info", ".egg-info", "__pycache__")):
                    continue
                key = f"venv_{name}"
                if key in self._discovered_servers:
                    continue
                self._discovered_servers[key] = {
                    "source": "venv", "addr": "", "module": name,
                    "tools": [], "trusted": False, "ok": True,
                    "error": "venv 候选包（仅报告，未自动握手）",
                    "discovered_at": now, "last_seen": now,
                }
        except Exception as e:  # noqa: BLE001 — L8 候选报告失败静默
            logger.warning("_scan_venv_packages 执行失败: %s", e)

    def _disco_tcp_rpc(self, conn: Dict[str, Any], method: str,
                       params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """TCP 一行 JSON-RPC 2.0 请求/读一行响应（帧格式与 stdio _rpc 一致；id 复用 self._msg_seq；error→RuntimeError）。"""
        self._msg_seq += 1
        req = {"jsonrpc": "2.0", "id": self._msg_seq, "method": method}
        if params is not None:
            req["params"] = params
        conn["sock"].sendall((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
        line = conn["f"].readline()
        if not line:
            raise RuntimeError("发现服务无响应（连接已断开）")
        resp = json.loads(line)
        if resp.get("error"):
            raise RuntimeError(str(resp["error"]))
        return resp.get("result", {})

    @staticmethod
    def _disco_init_params() -> Dict[str, Any]:
        """initialize 握手参数（TCP/stdio 候选共用）。"""
        return {"protocolVersion": _DISCO_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "tiandao-mcp-discovery", "version": "1.0"}}

    def _register_discovered_tools(self, server_key: str,
                                   tools: List[Dict[str, Any]]) -> List[str]:
        """把发现的工具挂进 _tool_handlers；撞名跳过（内部优先）；新工具默认未信任即拒绝。"""
        handlers = getattr(self, "_tool_handlers", {}) or {}
        schemas = getattr(self, "_tool_schemas", {}) or {}
        enabled_map = getattr(self, "_tool_enabled", None)
        # trusted_keys 静态命中 或 记录级 trust 标志（复活重注册须保持原信任）
        trusted = server_key in self._disco_trusted_keys or bool(
            (self._discovered_servers.get(server_key) or {}).get("trusted"))
        names: List[str] = []
        for t in tools or []:
            name = t.get("name", "")
            if not name:
                continue
            names.append(name)
            if name in handlers:
                continue  # 撞名跳过（同 _connect_external_servers 语义）
            handlers[name] = partial(self._call_discovered_external, server_key, name)
            schemas[name] = t.get("inputSchema", {})
            if isinstance(enabled_map, dict):
                enabled_map[name] = trusted
        return names

    def _probe_tcp(self, source: str, host: str, port: int) -> None:
        """单候选：TCP connect 探测→握手→tools/list→注册；活 key 跳过，死 key 重探复活（保留 discovered_at/trusted，先关旧 conn）。"""
        key = f"tcp_{host}_{port}"
        existing = self._discovered_servers.get(key)
        if existing is not None and existing.get("ok"):
            return  # 存活记录跳过；仅 ok=False 死记录进入复活重探
        try:
            sock = socket.create_connection((host, port), timeout=self._disco_timeout)
        except Exception as e:  # noqa: BLE001 — connect 失败
            logger.debug("_probe_tcp 执行失败: %s", e)
            if existing is not None:  # 死记录重探仍失败 → 更新 error，不崩
                existing["error"] = f"连接拒绝: {host}:{port}"
                existing["last_seen"] = 0.0
            return
        conn: Dict[str, Any] = {}
        try:
            sock.settimeout(self._disco_timeout * 3)  # 握手读给一点余量
            conn = {"sock": sock, "f": sock.makefile("r", encoding="utf-8")}
            try:  # initialize 宽容跳过（与 _connect_external_servers 同语义）
                self._disco_tcp_rpc(conn, "initialize", self._disco_init_params())
            except Exception as e:  # noqa: BLE001 — 轻量 server 无握手
                logger.debug("_probe_tcp 执行失败: %s", e)
            result = self._disco_tcp_rpc(conn, "tools/list")
            tool_names = self._register_discovered_tools(key, result.get("tools", []) or [])
            now = time.time()
            # 复活：保留原 discovered_at 与 trusted 标志，先关旧 conn 防泄漏
            discovered_at = existing.get("discovered_at", now) if existing else now
            trusted = existing.get("trusted", key in self._disco_trusted_keys) if existing else key in self._disco_trusted_keys
            if existing is not None:
                try: (existing.get("conn") or {}).get("sock").close()
                except Exception as e:  # noqa: BLE001
                    logger.debug("_probe_tcp 执行失败: %s", e)
            self._discovered_servers[key] = {
                "source": source, "addr": f"{host}:{port}", "module": "",
                "tools": tool_names, "trusted": trusted, "ok": True, "error": "",
                "discovered_at": discovered_at, "last_seen": now, "conn": conn,
            }
            logger.info("MCP 发现[%s %s:%d] 接入: %d 工具", source, host, port, len(tool_names))
        except Exception as e:  # noqa: BLE001 — 握手失败
            try: sock.close()
            except Exception as e:  # noqa: BLE001
                logger.debug("_probe_tcp 执行失败: %s", e)
            if existing is not None:  # 死记录重探失败 → 更新 error，保留原记录
                existing["ok"], existing["error"] = False, f"{type(e).__name__}: {e}"
                existing["last_seen"] = 0.0
            else:
                self._discovered_servers[key] = {
                    "source": source, "addr": f"{host}:{port}", "module": "",
                    "tools": [], "trusted": False, "ok": False,
                    "error": f"{type(e).__name__}: {e}",
                    "discovered_at": time.time(), "last_seen": 0.0}
            logger.debug("MCP 发现[%s:%d] 握手失败（跳过）: %s", host, port, e)

    def _resolve_spawn_python(self, root: str) -> str:
        """[P879-12] MCP 网关 spawn 解释器——直接拉 uv base（pyvenv.cfg home），灭 shim 双链。

        [P879-9] xpu/audio worker 同款模式（_resolve_interp）：.venv\\Scripts\\python.exe
        spawn 会产生"shim 监督桩 + uv 真身"成对进程。直接拉 base 无桩。
        fallback：.venv shim → sys.executable（保持既有可用性）。
        """
        try:
            _cfg_p = os.path.join(root, ".venv", "pyvenv.cfg")
            if os.path.exists(_cfg_p):
                with open(_cfg_p, "r", encoding="utf-8") as _f:
                    for _line in _f:
                        _s = _line.strip()
                        if _s.lower().startswith("home") and "=" in _s:
                            _home = _s.split("=", 1)[1].strip()
                            if _home and os.path.isfile(os.path.join(_home, "python.exe")):
                                return os.path.join(_home, "python.exe")
        except Exception as e:  # noqa: BLE001
            logger.warning("_resolve_spawn_python 执行失败: %s", e)
        _fallback = os.path.join(root, ".venv", "Scripts", "python.exe")
        if os.path.isfile(_fallback):
            return _fallback
        return sys.executable

    def _spawn_gateway_candidate(self, module: str) -> None:
        """项目网关模块 stdio spawn+握手（照抄 tianwang_mcp：uv base python -m 模块，PYTHONPATH=src+site-packages）；活 key 跳过，死 key 重探复活。"""
        key = f"stdio_{module}"
        existing = self._discovered_servers.get(key)
        if existing is not None and existing.get("ok"):
            return  # 存活记录跳过；仅 ok=False 死记录进入复活重探
        if self._gateway_in_external_cfg(module):
            return  # 配置 external_servers 已有（如 tianwang_mcp），跳过
        root = self._disco_root()
        venv_py = self._resolve_spawn_python(root)
        _site = os.path.join(root, ".venv", "Lib", "site-packages")
        _py_path = "src" + (os.pathsep + _site if os.path.isdir(_site) else "")
        cfg = {"command": [venv_py, "-m", module], "python_path": _py_path, "cwd": root}
        proc: Optional[Any] = None
        try:
            proc = self._spawn_client(cfg)
            try:  # initialize 宽容跳过（同既有语义）
                self._rpc(proc, "initialize", self._disco_init_params())
            except Exception as e:  # noqa: BLE001 — 轻量 server 无握手
                logger.warning("_spawn_gateway_candidate 执行失败: %s", e)
            result = self._rpc(proc, "tools/list")
            tool_names = self._register_discovered_tools(key, result.get("tools", []) or [])
            now = time.time()
            discovered_at = existing.get("discovered_at", now) if existing else now
            trusted = existing.get("trusted", key in self._disco_trusted_keys) if existing else key in self._disco_trusted_keys
            if existing is not None:  # 复活：旧 proc 若仍存活则回收防孤儿
                old_proc = existing.get("proc")
                if old_proc is not None:
                    try: old_proc.terminate()
                    except Exception as e:  # noqa: BLE001
                        logger.warning("_spawn_gateway_candidate 执行失败: %s", e)
            self._discovered_servers[key] = {
                "source": "stdio_gateway", "addr": "", "module": module,
                "tools": tool_names, "trusted": trusted, "ok": True, "error": "",
                "discovered_at": discovered_at, "last_seen": now, "proc": proc,
            }
            logger.info("MCP 发现[stdio %s] 接入: %d 工具", module, len(tool_names))
        except Exception as e:  # noqa: BLE001 — L8
            if proc is not None:
                try:
                    proc.kill()  # 半成品 proc 回收，防孤儿
                except Exception as e:  # noqa: BLE001
                    logger.warning("_spawn_gateway_candidate 执行失败: %s", e)
            if existing is not None:  # 死记录重探失败 → 更新 error，保留原记录
                existing["ok"], existing["error"] = False, f"{type(e).__name__}: {e}"
                existing["last_seen"] = 0.0
            else:
                self._discovered_servers[key] = {
                    "source": "stdio_gateway", "addr": "", "module": module,
                    "tools": [], "trusted": False, "ok": False,
                    "error": f"{type(e).__name__}: {e}",
                    "discovered_at": time.time(), "last_seen": 0.0,
                }
            logger.debug("MCP 发现[stdio %s] 握手失败（跳过）: %s", module, e)

    def discover(self) -> Dict[str, Any]:
        """全量自动发现：loopback+RFC1918 局域网 TCP 探测 + 项目网关 stdio 接入 + venv 包候选报告。绝不扫外网。"""
        try:
            if not getattr(self, "_disco_enabled", True):
                return {"ok": False, "error": "discovery.enabled=false"}
            tcp_cands: List[Tuple[str, str, int]] = []
            if "loopback" in self._disco_scope:
                for p in self._disco_ports_lb:
                    tcp_cands.append(("loopback", "127.0.0.1", p))
            if "lan" in self._disco_scope:
                for host in self._lan_hosts():
                    for p in self._disco_ports_lan:
                        tcp_cands.append(("lan", host, p))
            tcp_cands = tcp_cands[:self._disco_max_candidates]
            with ThreadPoolExecutor(max_workers=self._disco_max_workers) as pool:
                futs = [pool.submit(self._probe_tcp, s, h, p) for s, h, p in tcp_cands]
                for fut in as_completed(futs):
                    try:
                        fut.result()
                    except Exception as e:  # noqa: BLE001 — 单候选异常不连坐
                        logger.warning("discover 执行失败: %s", e)
            for gw in self._scan_gateway_modules():
                self._spawn_gateway_candidate(gw)
            self._scan_venv_packages()
            return {
                "ok": True,
                "candidates_probed": len(tcp_cands),
                "server_count": len(self._discovered_servers),
                "trusted_count": sum(1 for v in self._discovered_servers.values() if v.get("trusted")),
            }
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def _unbind_discovered_tools(self, server_key: str) -> None:
        """失联服务解绑其工具条目（_discovered_servers 记录保留）。"""
        handlers = getattr(self, "_tool_handlers", {}) or {}
        schemas = getattr(self, "_tool_schemas", {}) or {}
        enabled_map = getattr(self, "_tool_enabled", {}) or {}
        for tname in list(handlers.keys()):
            h = handlers.get(tname)
            if not (isinstance(h, partial) and
                    getattr(getattr(h, "func", None), "__name__", "")
                    == "_call_discovered_external"):
                continue
            args = getattr(h, "args", ()) or ()
            if args and str(args[0]) == server_key:
                handlers.pop(tname, None)
                schemas.pop(tname, None)
                enabled_map.pop(tname, None)

    def rescan(self) -> Dict[str, Any]:
        """增量活性重探：活→更新 last_seen；失联→ok=False、error='服务消失' 并解绑工具。venv 不重探。"""
        try:
            alive = dead = 0
            now = time.time()
            for key, info in list(self._discovered_servers.items()):
                if info.get("source") == "venv":
                    continue
                conn, proc = info.get("conn"), info.get("proc")
                ok_now = False
                try:
                    if conn is not None:
                        self._disco_tcp_rpc(conn, "tools/list"); ok_now = True
                    elif proc is not None:
                        ok_now = proc.poll() is None
                except Exception as e:  # noqa: BLE001 — 探测失败=失联
                    logger.warning("rescan 执行失败: %s", e)
                    ok_now = False
                if ok_now:
                    info["last_seen"], info["ok"], info["error"] = now, True, ""
                    alive += 1
                else:
                    info["ok"], info["error"] = False, "服务消失"
                    self._unbind_discovered_tools(key)
                    dead += 1
            return {"ok": True, "alive": alive, "dead": dead}
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def trust(self, server_key: str) -> Dict[str, Any]:
        """信任发现服务：trusted=True，其工具加入 _tool_enabled。"""
        try:
            info = self._discovered_servers.get(server_key)
            if info is None:
                res = {"ok": False, "server_key": server_key,
                       "error": f"未发现的服务: {server_key}"}
                self._admin_audit({"ok": False, "action": "trust",
                                   "target": server_key, "error": res["error"]})
                return res
            info["trusted"] = True
            enabled_map = getattr(self, "_tool_enabled", None)
            if isinstance(enabled_map, dict):
                for tname in info.get("tools", []):
                    if tname in (getattr(self, "_tool_handlers", {}) or {}):
                        enabled_map[tname] = True
            res = {"ok": True, "server_key": server_key, "trusted": True,
                   "tools": info.get("tools", [])}
            self._admin_audit({"ok": True, "action": "trust", "target": server_key,
                               "result_head": f"{len(res['tools'])} 工具放行"})
            return res
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "server_key": server_key,
                    "error": f"{type(e).__name__}: {e}"}

    def untrust(self, server_key: str) -> Dict[str, Any]:
        """收回信任：trusted=False，其工具移出 _tool_enabled（handler 保留）。"""
        try:
            info = self._discovered_servers.get(server_key)
            if info is None:
                res = {"ok": False, "server_key": server_key,
                       "error": f"未发现的服务: {server_key}"}
                self._admin_audit({"ok": False, "action": "untrust",
                                   "target": server_key, "error": res["error"]})
                return res
            info["trusted"] = False
            enabled_map = getattr(self, "_tool_enabled", None)
            if isinstance(enabled_map, dict):
                for tname in info.get("tools", []):
                    enabled_map[tname] = False
            res = {"ok": True, "server_key": server_key, "trusted": False}
            self._admin_audit({"ok": True, "action": "untrust",
                               "target": server_key, "result_head": "收回信任"})
            return res
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "server_key": server_key,
                    "error": f"{type(e).__name__}: {e}"}

    def _call_discovered_external(self, server_key: str, tool_name: str,
                                  args: Dict[str, Any]) -> str:
        """未信任直接返回拒绝文本；已信任按 conn/proc 分流走 TCP 换行帧或 stdio _rpc。"""
        info = self._discovered_servers.get(server_key)
        if info is None:
            raise RuntimeError(f"发现服务[{server_key}]不存在")
        if not info.get("trusted"):
            return (f"未信任的发现服务（server_key={server_key}），"
                    f"请先 mcp_admin trust 或加入配置 discovery.trusted_keys")
        if not info.get("ok"):
            raise RuntimeError(
                f"发现服务[{server_key}]不可用: {info.get('error')}")
        conn = info.get("conn")
        if conn is not None:
            result = self._disco_tcp_rpc(conn, "tools/call", {"name": tool_name, "arguments": args})
        else:
            result = self._rpc(info["proc"], "tools/call", {"name": tool_name, "arguments": args})
        content = result.get("content", []) or []
        texts = [c.get("text", "") for c in content
                 if isinstance(c, dict) and c.get("type") == "text"]
        return (" ".join(texts)[:_DISCO_MAX_RESULT_LEN]) or "工具返回空"

    def list_discovered(self) -> Dict[str, Any]:
        """已发现服务清单（server_key/来源/工具数/状态/trusted）。"""
        try:
            return {"ok": True, "servers": [
                {"server_key": k, "source": v.get("source"),
                 "addr": v.get("addr", ""), "module": v.get("module", ""),
                 "tool_count": len(v.get("tools", []) or []),
                 "trusted": bool(v.get("trusted")), "ok": bool(v.get("ok")),
                 "error": v.get("error", ""), "last_seen": v.get("last_seen")}
                for k, v in sorted(self._discovered_servers.items())]}
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def _discovery_report(self) -> Dict[str, Any]:
        """get_activation_report 挂载段：发现层概览 + 服务清单。"""
        try:
            discovered = getattr(self, "_discovered_servers", {}) or {}
            return {
                "enabled": getattr(self, "_disco_enabled", False),
                "scope": list(getattr(self, "_disco_scope", []) or []),
                "server_count": len(discovered),
                "trusted_count": sum(1 for v in discovered.values() if v.get("trusted")),
                "servers": self.list_discovered().get("servers", []),
                "rescan_interval_seconds": getattr(self, "_disco_rescan_interval", 300.0),
                "note": "周期 rescan+discover 由 MCPHubRescanMixin daemon 线程执行（间隔>0 生效）；仅扫 RFC1918 内网，禁扫外网",
            }
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_discovery_report 执行失败: %s", e)
            return {"enabled": False, "servers": []}


__all__ = ["MCPHubDiscoveryMixin"]
