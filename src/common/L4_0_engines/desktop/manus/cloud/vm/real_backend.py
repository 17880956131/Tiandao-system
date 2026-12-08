# -*- coding: utf-8 -*-
"""
Manus VM 真实后端 — P76 系统侧真实手脚（魄侧执行能力真实化）

背景：desktop/manus/cloud/vm/agent.py 的 VMFileSystem/VMTerminal/VMBrowser 全是
内存仿真（假文件 dict、写死"Command executed successfully"、假网页）→ 天工任务
分解得再好也产不出真实交付物。本模块提供与仿真类**接口全兼容**的真实实现：

  - RealVMFileSystem : 沙箱根目录真实文件读写/list/delete（路径越界拒绝）
  - RealVMTerminal    : subprocess 真实执行（危险命令黑名单 + 超时）
  - RealVMCodeEditor  : 真实文件读写（复用 RealVMFileSystem）
  - RealVMBrowser     : 真实 HTTP GET → 文本提取（L12 流量控制：默认不联网+限流）
  - build_real_backend: 配置驱动装配入口（L8 失败回退仿真）

硬约束：补丁方法论（逻辑全在本文件，agent.py ≤5 行接线）/ L8 降级 / 配置驱动
（manus_vm.yaml，默认仿真零回归）/ L12 流量控制 / 沙箱路径安全。
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# 危险命令黑名单（真实终端防护，防自杀式操作）
_DANGEROUS_MARKERS = (
    "rm -rf /", "rm -fr /", "rm -rf ~", "mkfs", "dd if=",
    ":(){", "shutdown", "reboot", "format c:", "del /s /q c:\\",
)


def _load_vm_config() -> Dict[str, Any]:
    """读 configs/common/desktop/manus_vm.yaml（manus_vm 段）；缺失 → 空 dict（全默认仿真）"""
    _path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))))), "configs", "manus_vm.yaml")
    # P327: 优先走配置路由（配置文件已迁移到 configs/desktop/）；
    # 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg("manus_vm", required=False)
        if _routed:
            _path = _routed
    except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
        logger.debug("_load_vm_config 执行失败: %s", e)
    try:
        import yaml
        if os.path.exists(_path):
            with open(_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("manus_vm") or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("manus_vm 配置加载失败(用默认): %s", str(e)[:100])
    return {}


class RealVMFileSystem:
    """真实文件系统：沙箱根目录内真实读写；虚拟路径(/home/manus/workspace/x)映射到沙箱"""

    def __init__(self, root: str,
                 home_dir: str = "/home/manus",
                 workspace_dir: str = "/home/manus/workspace"):
        self.root = os.path.abspath(root)
        self.home_dir = home_dir
        self.workspace_dir = workspace_dir
        self.size_bytes = 0
        os.makedirs(self.root, exist_ok=True)

    # ── 路径映射与安全 ──

    def _resolve(self, vpath: str) -> Optional[str]:
        """虚拟路径 → 沙箱内真实绝对路径；越界/非法 → None"""
        if not vpath:
            vpath = "/"
        rel = vpath
        consumed = False
        for prefix in (self.workspace_dir, self.home_dir):
            if vpath == prefix or vpath.startswith(prefix + "/"):
                rel = vpath[len(prefix):].lstrip("/")
                consumed = True
                break
        if not consumed and str(vpath).startswith("/"):
            # 绝对路径必须限定在 /home/manus（VM home 语义）；其余视为越界拒绝
            return None
        rel = rel.lstrip("/\\")
        if not rel or rel in (".", "/"):
            target = self.root
        else:
            target = os.path.abspath(os.path.join(self.root, rel))
        # 越界拒绝（沙箱安全：禁止 .. 逃逸到沙箱外）
        if target != self.root and not target.startswith(self.root + os.sep):
            return None
        return target
    def _to_vpath(self, abs_path: str) -> str:
        rel = os.path.relpath(abs_path, self.root).replace("\\", "/")
        if rel == ".":
            return self.workspace_dir
        return f"{self.workspace_dir}/{rel}"

    # ── 兼容属性：files（只读快照；兼容 create_snapshot）──

    @property
    def files(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        try:
            for dirpath, _dirs, filenames in os.walk(self.root):
                for fn in filenames:
                    ap = os.path.join(dirpath, fn)
                    try:
                        with open(ap, "r", encoding="utf-8", errors="replace") as f:
                            out[self._to_vpath(ap)] = f.read()
                    except OSError as e:
                        logger.warning("files 执行失败: %s", e)
                        out[self._to_vpath(ap)] = ""
        except OSError as e:
            logger.warning("files 执行失败: %s", e)
        return out

    @files.setter
    def files(self, snapshot: Dict[str, str]) -> None:
        """全量恢复快照（兼容 rollback_to_snapshot：清空沙箱后按快照写回）"""
        try:
            if os.path.isdir(self.root):
                shutil.rmtree(self.root, ignore_errors=True)
            os.makedirs(self.root, exist_ok=True)
            for vpath, content in (snapshot or {}).items():
                self.write_file(vpath, content or "")
        except OSError as e:
            logger.warning("files 执行失败: %s", e)
            logger.warning("Manus 文件系统快照恢复失败(忽略)")

    # ── 操作 ──

    def write_file(self, path: str, content: str) -> bool:
        target = self._resolve(path)
        if target is None:
            return False
        try:
            os.makedirs(os.path.dirname(target) or self.root, exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
            self.size_bytes += len(content.encode("utf-8"))
            return True
        except OSError as e:
            logger.debug("Manus 写文件失败 %s: %s", path, e)
            return False

    def read_file(self, path: str) -> Optional[str]:
        target = self._resolve(path)
        if target is None or not os.path.isfile(target):
            return None
        try:
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError as e:
            logger.warning("read_file 执行失败: %s", e)
            return None

    def list_dir(self, path: str = "/") -> List[str]:
        target = self._resolve(path)
        if target is None or not os.path.isdir(target):
            return []
        try:
            return sorted(os.listdir(target))
        except OSError as e:
            logger.warning("list_dir 执行失败: %s", e)
            return []

    def delete_file(self, path: str) -> bool:
        target = self._resolve(path)
        if target is None:
            return False
        try:
            if os.path.isfile(target):
                os.remove(target)
                return True
            return False
        except OSError as e:
            logger.warning("delete_file 执行失败: %s", e)
            return False

    def to_dict(self) -> Dict:
        return {"root": self.root, "files_count": len(self.files)}


class RealVMTerminal:
    """真实终端：subprocess 真实执行；危险命令黑名单 + 超时 + 输出截断"""

    def __init__(self, root: str,
                 working_dir: str = "/home/manus",
                 timeout_s: float = 15.0):
        self.root = os.path.abspath(root)
        self.working_dir = working_dir
        self.timeout_s = float(timeout_s)
        self.command_history: List[Dict[str, Any]] = []
        self.env_vars: Dict[str, str] = {}

    def execute(self, command: str) -> Dict[str, Any]:
        cmd = str(command or "")[:500]
        entry = {
            "command": cmd[:200], "exit_code": 0,
            "stdout": "", "stderr": "", "ms": 0.0, "timestamp": time.time(),
        }
        low = cmd.lower()
        if any(m in low for m in _DANGEROUS_MARKERS):
            entry.update({"exit_code": 1, "stderr": "危险命令被拒绝(安全黑名单)"})
            self.command_history.append(entry)
            return entry
        # [P76] Windows .venv python.exe 是 uv trampoline，subprocess 经 PATH 调用
        # `python` 会 spawn 失败(entity not found) → 命令头 python/python3/py 替换为
        # 当前真实解释器路径（保证沙箱内代码真实执行）。
        cmd = self._resolve_python(cmd)
        t0 = time.time()
        try:
            r = subprocess.run(
                cmd, shell=True, cwd=self.root, capture_output=True, text=True,
                timeout=self.timeout_s,
                env={**os.environ, **self.env_vars},
            )
            entry.update({
                "exit_code": r.returncode,
                "stdout": (r.stdout or "")[:3000],
                "stderr": (r.stderr or "")[:1000],
            })
        except subprocess.TimeoutExpired as e:
            logger.warning("execute 执行失败: %s", e)
            entry.update({"exit_code": 124, "stderr": f"命令超时({self.timeout_s:.0f}s)"})
        except Exception as e:  # noqa: BLE001 — L8
            entry.update({"exit_code": 1, "stderr": str(e)[:200]})
        entry["ms"] = round((time.time() - t0) * 1000, 1)
        self.command_history.append(entry)
        return entry

    @staticmethod
    def _resolve_python(cmd: str) -> str:
        """命令头 python/python3/py → 当前真实解释器路径（Windows .venv trampoline 规避）"""
        import sys as _sys
        stripped = cmd.lstrip()
        head = stripped.split(" ", 1)[0].strip().lower()
        if head in ("python", "python3", "py"):
            rest = stripped.split(" ", 1)[1] if " " in stripped else ""
            return f'"{_sys.executable}"' + (" " + rest if rest else "")
        return cmd

    def to_dict(self) -> Dict:
        return {"history": len(self.command_history), "cwd": self.working_dir}


class RealVMCodeEditor:
    """真实编辑器：读写真实文件（复用 RealVMFileSystem）"""

    def __init__(self, fs: RealVMFileSystem):
        self._fs = fs
        self.open_files: Dict[str, bool] = {}
        self.current_file: str = ""

    def open(self, path: str, content: str = "") -> None:
        self.open_files[path] = True
        self.current_file = path
        if content:
            self._fs.write_file(path, content)

    def edit(self, path: str, content: str) -> None:
        self._fs.write_file(path, content)
        self.open_files[path] = True

    def get_content(self, path: str) -> str:
        c = self._fs.read_file(path)
        return c or ("" if not self.open_files.get(path) else "")

    def to_dict(self) -> Dict:
        return {"open_files": len(self.open_files), "current": self.current_file[:40]}


class RealVMBrowser:
    """真实浏览器（文本级）：HTTP GET → HTML 文本提取。

    L12 流量控制：allow_network 默认 False（不联网）；开启后按 rate_limit_min 限流。
    无渲染引擎 → screenshot 为占位说明（诚实）。
    """

    def __init__(self, allow_network: bool = False,
                 rate_limit_min: float = 1.0,
                 max_bytes: int = 262144,
                 user_agent: str = "ManusAgent/1.0"):
        self.allow_network = bool(allow_network)
        self.rate_limit_min = max(0.1, float(rate_limit_min))
        self.max_bytes = int(max_bytes)
        self.url = "about:blank"
        self.pages: List[Dict[str, Any]] = []
        self.cookies: Dict[str, str] = {}
        self.user_agent = user_agent
        self._last_fetch_at = 0.0

    def _rate_ok(self) -> bool:
        if self._last_fetch_at <= 0:
            return True
        return (time.time() - self._last_fetch_at) >= self.rate_limit_min * 60

    def navigate(self, url: str) -> Dict[str, Any]:
        u = str(url or "")
        base = {"url": u[:200], "title": "", "status": 0,
                "content_snippet": "", "timestamp": time.time(),
                "authenticated": "login" not in u.lower()}
        if not u.startswith(("http://", "https://")):
            base.update({"status": 400, "content_snippet": "仅支持 http/https URL"})
            self.url = u
            return base
        if not self.allow_network:
            self.url = u
            base.update({"status": 403,
                         "content_snippet": "网络未启用(manus_vm.browser_allow_network=false, L12 流量控制)"})
            return base
        if not self._rate_ok():
            self.url = u
            base.update({"status": 429,
                         "content_snippet": f"浏览器限流中({self.rate_limit_min}/min)"})
            return base
        import urllib.request
        try:
            req = urllib.request.Request(u, headers={"User-Agent": self.user_agent})
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read(self.max_bytes + 1)
                html = raw[:self.max_bytes].decode("utf-8", errors="replace")
                self._last_fetch_at = time.time()
                page = {
                    "url": u[:200], "title": self._extract_title(html),
                    "status": getattr(resp, "status", 200),
                    "content_snippet": self._html_to_text(html)[:500],
                    "timestamp": time.time(),
                    "authenticated": "login" not in u.lower(),
                }
                self.pages.append(page)
                self.url = u
                return page
        except Exception as e:  # noqa: BLE001 — L8
            self.url = u
            base.update({"status": 0, "content_snippet": f"抓取失败: {str(e)[:120]}"})
            return base

    def extract_text(self) -> str:
        if not self.pages:
            return ""
        return self.pages[-1].get("content_snippet", "")

    def screenshot(self) -> str:
        return "[screenshot:浏览器为文本级抓取，无渲染引擎]"

    @staticmethod
    def _extract_title(html: str) -> str:
        m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
        return m.group(1).strip()[:100] if m else ""

    @staticmethod
    def _html_to_text(html: str) -> str:
        class _P(HTMLParser):
            def __init__(self):
                super().__init__()
                self.parts: List[str] = []
            def handle_data(self, data):
                d = " ".join(data.split())
                if d:
                    self.parts.append(d)
        p = _P()
        try:
            p.feed(html)
        except Exception as e:  # noqa: BLE001 — 解析容错
            logger.warning("_html_to_text 执行失败: %s", e)
        return " ".join(p.parts)[:1000]

    def to_dict(self) -> Dict:
        return {"url": self.url[:60], "pages_visited": len(self.pages),
                "network": self.allow_network}


def build_real_backend(vm_id: str = "") -> Dict[str, Any]:
    """配置驱动装配真实后端四件套（L8：失败 → 空 dict，调用方保持仿真）"""
    try:
        cfg = _load_vm_config()
        # 环境变量强制开关（验证/测试用，不落盘；正式走 yaml real_backend）
        _force = os.environ.get("TIANDAO_MANUS_REAL", "").strip()
        if _force in ("1", "true", "True"):
            cfg = {**cfg, "real_backend": True}
        if not bool(cfg.get("real_backend", False)):
            return {}
        root = os.path.join(
            os.path.abspath(cfg.get("sandbox_root", "data/manus_workspace")),
            f"vm_{vm_id or int(time.time() * 1000)}",
        )
        fs = RealVMFileSystem(root)
        terminal = RealVMTerminal(root, timeout_s=float(cfg.get("terminal_timeout_s", 15)))
        editor = RealVMCodeEditor(fs)
        browser = RealVMBrowser(
            allow_network=bool(cfg.get("browser_allow_network", False)),
            rate_limit_min=float(cfg.get("browser_rate_limit_min", 1) or 1),
            max_bytes=int(cfg.get("max_http_bytes", 262144) or 262144),
        )
        logger.info("[P76] Manus 真实后端已装配: root=%s network=%s",
                    root, browser.allow_network)
        return {"fs": fs, "terminal": terminal, "editor": editor,
                "browser": browser, "root": root}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("[P76] Manus 真实后端构建失败(回退仿真): %s", str(e)[:120])
        return {}
