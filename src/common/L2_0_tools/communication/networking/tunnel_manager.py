"""
天道公网隧道管理器 — 多引擎自动降级

参考 bore / tunnelto / localtunnel / ngrok 设计:
  - 优先级: lt(全局) > npx localtunnel > tunnelto > ngrok > bore > cloudflared
  - 自动检测可用工具, 首个成功即返回
  - 将本地 localhost:7860 暴露到公网, 手机4G/外网可访问
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L1_0_definitions.brand import get_env_var

import os, sys, time, threading, subprocess, re, shutil, json
from typing import Optional

import logging
from common.L1_0_definitions.brand import get_logger
_logger = get_logger("tunnel")


def _find_project_root() -> str:
    """从本文件逐级上溯，定位含 src 的项目根目录"""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        if os.path.basename(d) == "src":
            return os.path.dirname(d)
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return ""


def _load_tunnel_config() -> dict:
    """读取 configs/systems/policy/security.yaml → security.tunnel 段（配置驱动，L8 缺失降级默认）。

    2026-08-22 落地：隧道默认端口从硬编码 7860（仅 Web）改为配置驱动，
    默认 5050（对齐手机网关协议 chat_server.port）。
    """
    cfg = {"enabled": False, "default_port": 5050, "tool": "auto"}
    try:
        from common.L2_0_tools.path.canon import path_canon
        import yaml as _yaml
        _p = None
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _p = _get_cfg("security", required=False)
        except Exception:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
            _p = None
        if not _p:
            _p = str(path_canon.get_configs_dir("security.yaml"))
        if _p and os.path.exists(_p):
            with open(_p, "r", encoding="utf-8") as _f:
                _t = (_yaml.safe_load(_f.read())
                      .get("security", {}).get("tunnel", {}) or {})
            cfg["enabled"] = bool(_t.get("enabled", False))
            cfg["default_port"] = int(_t.get("default_port", 5050))
            cfg["tool"] = str(_t.get("tool", "auto") or "auto")
    except Exception as _e:  # noqa: BLE001 — L8
        _logger.debug("[tunnel] 配置读取失败，使用默认: %s", _e)
    return cfg


def _write_runtime_public_url(url: str):
    """隧道就绪后把公网地址写入服务运行时状态文件

    dashboard.py 的 /api/discover 与桌面端自动扫描都读此文件，
    实现跨进程的服务发现（隧道 URL 每次随机，必须动态登记）。
    """
    root = _find_project_root()
    if not root:
        return
    path = os.path.join(root, "data", "states", "server_runtime.json")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        existing = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        existing["public_url"] = url
        existing["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
        _logger.info("[tunnel] 公网地址已登记到状态文件: %s", url)
    except Exception as e:
        _logger.debug("[tunnel] 状态文件写入失败: %s", e)


class TunnelInfo(ToolBase):
    def __init__(self):
        self.public_url: str = ""
        self.tool: str = ""
        self.pid: Optional[int] = None
        self.started_at: float = 0.0
        self.error: str = ""


class TunnelManager(ToolBase):
    _instance: Optional["TunnelManager"] = None

    @classmethod
    def get_instance(cls) -> "TunnelManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._tunnel: Optional[TunnelInfo] = None
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._tools_dir = self._resolve_tools_dir()

    @staticmethod
    def _resolve_tools_dir() -> str:
        root = _find_project_root()
        return os.path.join(root, "scripts") if root else ""

    def get_status(self) -> dict:
        with self._lock:
            if self._tunnel and self._tunnel.public_url:
                alive = self._process is not None and self._process.poll() is None
                return {
                    "active": alive,
                    "public_url": self._tunnel.public_url,
                    "tool": self._tunnel.tool,
                    "uptime_s": round(time.time() - self._tunnel.started_at, 0),
                    "chat_url": self._tunnel.public_url.rstrip('/') + '/chat',
                }
            return {"active": False, "public_url": "", "tool": "", "uptime_s": 0}

    def get_tools_available(self) -> dict:
        info = {}
        ssh = shutil.which("ssh") or os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "OpenSSH", "ssh.exe")
        info["localhost_run_ssh"] = bool(ssh) and os.path.exists(ssh)
        lt = shutil.which("lt")
        info["lt"] = bool(lt) and lt
        npx = shutil.which("npx")
        info["npx_localtunnel"] = bool(npx)
        tt = os.path.join(self._tools_dir, "tunnelto.exe")
        info["tunnelto"] = os.path.exists(tt) and os.path.getsize(tt) > 1000
        ng = shutil.which("ngrok")
        info["ngrok"] = bool(ng)
        be = shutil.which("bore") or os.path.join(self._tools_dir, "bore.exe")
        info["bore"] = os.path.exists(be) and os.path.getsize(be) > 1000
        cf = shutil.which("cloudflared")
        info["cloudflared"] = bool(cf)
        frp = os.path.join(self._tools_dir, "frpc.exe")
        info["frpc"] = os.path.exists(frp) and os.path.getsize(frp) > 1000
        return info

    def start(self, port: int = None, tool: str = "auto") -> TunnelInfo:
        # 配置驱动：port/tool 未显式指定时读 security.yaml tunnel 段（默认 5050）
        _cfg = _load_tunnel_config()
        if port is None:
            port = int(_cfg.get("default_port", 5050))
        if tool == "auto":
            tool = str(_cfg.get("tool", "auto") or "auto")
        with self._lock:
            if self._process:
                try:
                    self._process.kill()
                except Exception as e:
                    _logger.debug("start 操作失败: %s", e)
                self._process = None
            self._tunnel = TunnelInfo()
            self._tunnel.started_at = time.time()

        candidates = self._resolve_tools(tool)
        names = [n for n, _ in candidates]
        _logger.info("[tunnel] 可用工具: %s, 目标端口=%d", names, port)

        for tool_name, cmd_builder in candidates:
            try:
                result = self._try_start(tool_name, cmd_builder, port)
                if result:
                    return result
            except Exception as e:
                _logger.debug("[tunnel] %s 启动异常: %s", tool_name, e)

        with self._lock:
            self._tunnel.error = "无可用隧道工具"
        return self._tunnel

    def stop(self):
        with self._lock:
            if self._process:
                try:
                    self._process.kill()
                except Exception as e:
                    _logger.debug("stop 操作失败: %s", e)
                self._process = None
            if self._tunnel:
                self._tunnel.public_url = ""

    def _resolve_tools(self, tool: str):
        candidates = []

        # 0) localhost.run — 免费 SSH 反向隧道，纯 TCP 透传（对 SSE 长连接友好，实测 24s 流式可通）
        if tool in ("auto", "localhost_run", "localrun", "ssh"):
            ssh = shutil.which("ssh")
            if not ssh:
                fallback = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "OpenSSH", "ssh.exe")
                if os.path.exists(fallback):
                    ssh = fallback
            if ssh:
                candidates.append(("localhost-run", lambda p: [ssh, "-o", "StrictHostKeyChecking=no",
                                                              "-o", "ServerAliveInterval=30",
                                                              "-R", f"80:localhost:{p}", "nokey@localhost.run"]))

        # 1) 全局 lt 命令 (npm i -g localtunnel)
        if tool in ("auto", "localtunnel", "lt"):
            lt = shutil.which("lt")
            if lt:
                candidates.append(("lt", lambda p: [lt, "--port", str(p)]))

        # 2) npx localtunnel
        if tool in ("auto", "localtunnel"):
            npx = shutil.which("npx")
            if npx:
                candidates.append(("npx-localtunnel", lambda p: [npx, "--yes", "localtunnel", "--port", str(p)]))

        # 3) tunnelto
        if tool in ("auto", "tunnelto"):
            exe = os.path.join(self._tools_dir, "tunnelto.exe")
            if os.path.exists(exe) and os.path.getsize(exe) > 1000:
                candidates.append(("tunnelto", lambda p: [exe, "--port", str(p)]))

        # 4) ngrok (npm i -g ngrok)
        if tool in ("auto", "ngrok"):
            ng = shutil.which("ngrok")
            if ng:
                candidates.append(("ngrok", lambda p: [ng, "http", str(p)]))

        # 5) bore
        if tool in ("auto", "bore"):
            be = shutil.which("bore") or os.path.join(self._tools_dir, "bore.exe")
            if os.path.exists(be) and os.path.getsize(be) > 1000:
                candidates.append(("bore", lambda p: [be, "local", str(p), "--to", "bore.pub"]))

        # 6) cloudflared
        if tool in ("auto", "cloudflared"):
            cf = shutil.which("cloudflared")
            if cf:
                candidates.append(("cloudflared", lambda p: [cf, "tunnel", "--url", f"http://localhost:{p}"]))

        # 7) frp 国内穿透 (frpc.exe 已下载)
        if tool in ("auto", "frp"):
            frp = os.path.join(self._tools_dir, "frpc.exe")
            if os.path.exists(frp) and os.path.getsize(frp) > 1000:
                candidates.append(("frp", lambda p: self._frp_cmd(frp, p)))

        return candidates

    def _frp_cmd(self, exe: str, port: int) -> list:
        cfg = self._generate_frp_config(port)
        cfg_path = os.path.join(self._tools_dir, "frpc_tiandao.ini")
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(cfg)
        _logger.info("[tunnel] frp 配置写入 %s", cfg_path)
        return [exe, "-c", cfg_path]

    def _generate_frp_config(self, port: int) -> str:
        cfg = (
            "[common]\n"
            "server_addr = 127.0.0.1\n"
            "server_port = 7000\n"
        )
        token = get_env_var("FRP_TOKEN", "")
        addr = get_env_var("FRP_ADDR", "")
        if addr:
            parts = addr.split(":")
            cfg = "[common]\nserver_addr = " + parts[0] + "\nserver_port = " + (parts[1] if len(parts) > 1 else "7000") + "\n"
        if token:
            cfg += "token = " + token + "\n"
        cfg += (
            "\n[tiandao_web]\n"
            "type = http\n"
            "local_ip = 127.0.0.1\n"
            "local_port = " + str(port) + "\n"
            "subdomain = tiandao\n"
        )
        return cfg

    def _try_start(self, tool_name: str, cmd_builder, port: int) -> Optional[TunnelInfo]:
        cmd = cmd_builder(port)
        _logger.info("[tunnel] 尝试 %s: %s", tool_name, " ".join(cmd))

        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            # [P484] 父死子亡：隧道子进程 Assign 到主进程 Job Object，主进程死亡自动终止
            try:
                from common.L3_0_base.os_abstraction import get_os_adapter
                get_os_adapter()._assign_to_job(self._process)
            except Exception as e:
                _logger.debug("_try_start 操作失败: %s", e)
        except FileNotFoundError:
            _logger.debug("[tunnel] %s 未找到", tool_name)
            return None

        url = None
        deadline = time.time() + 20

        patterns = [
            r'(https?://[^\s]+\.lhr\.life)',
            r'(https?://[^\s]+\.loca\.lt)',
            r'(https?://[^\s]+\.tunnelto\.dev)',
            r'(https?://[^\s]+\.ngrok\.io)',
            r'(https?://[^\s]+\.ngrok-free\.app)',
            r'(https?://[^\s]+\.bore\.pub)',
            r'(https?://[^\s]+\.trycloudflare\.com)',
            r'(https?://[^\s]+\.sakura\.frp)',
            r'(https?://[^\s]+\.frp[^\s]*)',
        ]

        for line in iter(self._process.stdout.readline, ""):
            line = line.strip()
            if not line:
                continue
            _logger.debug("[tunnel:%s] %s", tool_name, line)

            for pat in patterns:
                match = re.search(pat, line)
                if match:
                    url = match.group(1)
                    break
            if url:
                break

            # frp 成功标志行: start proxy success
            if tool_name == "frp" and ("start proxy success" in line or "success" in line.lower()):
                url = self._frp_url or "frp://local"

            if time.time() > deadline:
                break

        if url:
            with self._lock:
                self._tunnel.public_url = url
                self._tunnel.tool = tool_name
                self._tunnel.pid = self._process.pid
            _logger.info("[tunnel] %s 公网隧道就绪: %s", tool_name, url)
            _write_runtime_public_url(url)
            return self._tunnel

        _logger.debug("[tunnel] %s 等待超时, 无可用URL", tool_name)
        try:
            self._process.kill()
        except Exception as e:
            _logger.debug("_try_start 操作失败: %s", e)
        self._process = None
        return None


_tunnel_manager: Optional[TunnelManager] = None


def get_tunnel_manager() -> TunnelManager:
    global _tunnel_manager
    if _tunnel_manager is None:
        _tunnel_manager = TunnelManager.get_instance()
    return _tunnel_manager
