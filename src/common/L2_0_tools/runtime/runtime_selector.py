# -*- coding: utf-8 -*-
"""多语言运行时执行抽象层 — Tiandao OS 系统侧能力选择器

职责:
  1. 读 configs/common/runtime/runtimes.yaml（经 P327 路由名 "runtimes"，配置驱动，禁止硬编码运行时列表）
  2. 探测各启用运行时是否可用（cmd 存在 + 版本命令可执行）
  3. select(): 按语言名选择可用运行时，缺失返回原因（L8 优雅降级）
  4. run():    分派命令到对应语言运行时执行，缺失时抛 RuntimeUnavailable

设计原则:
  - 动态激活：enabled=false 或探测不到的运行时自动跳过，不阻断系统
  - 优雅降级：缺失记录原因供上层提示，绝不静默崩溃
  - 多语言兼容：内核不绑定语言，系统侧任务按语言分派到已装运行时

参考: docs/design/TiandaoOS多语言运行时层与执行抽象层专项方案.md
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

try:
    import yaml
except Exception:  # pragma: no cover - yaml 缺失时仅用内置空配置
    yaml = None

import logging

logger = logging.getLogger("runtime_selector")


class RuntimeUnavailableError(RuntimeError):
    """目标语言运行时不可用（未安装或未启用）"""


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


_DEFAULT_CONFIG_PATH = os.path.join(_find_project_root(), "configs", "runtimes.yaml")
# P327: 优先走配置路由（runtimes.yaml 已迁移到 configs/runtime/）；
# 路由不可用时降级为 configs/ 根目录默认路径（L8 自护）。
_CONFIG_PATH = _DEFAULT_CONFIG_PATH
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _CONFIG_PATH = _get_cfg("runtimes", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:
    logger.debug("模块操作失败: %s", e)


class RuntimeSelector:
    """多语言运行时能力探测与选择器（单例）"""

    _instance: Optional["RuntimeSelector"] = None

    @classmethod
    def get_instance(cls) -> "RuntimeSelector":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self, config_path: str = None):
        self._config_path = config_path or _CONFIG_PATH
        self._lock = threading.Lock()
        self._registry: Dict[str, dict] = {}     # 配置登记表（启用项）
        self._capabilities: Dict[str, dict] = {} # 探测结果: lang -> {available, version, path, reason}
        self._loaded_at: float = 0.0
        self._load_config()

    # ── 配置加载（配置驱动） ──
    def _load_config(self):
        cfg = {}
        if yaml is not None and os.path.exists(self._config_path):
            try:
                with open(self._config_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
            except Exception as e:
                logger.warning("runtimes.yaml 加载失败: %s", e)
        runtimes = cfg.get("runtimes", {})
        for name, meta in runtimes.items():
            if not isinstance(meta, dict):
                continue
            if not meta.get("enabled", True):
                continue
            self._registry[name] = meta
        if not self._registry:
            logger.warning("无启用运行时登记（runtimes.yaml 缺失或全禁用）")
        self._loaded_at = time.time()

    def reload(self):
        """配置变更后重新加载（动态激活：新增运行时即时纳入）"""
        with self._lock:
            self._registry.clear()
            self._capabilities.clear()
            self._load_config()

    # ── 能力探测 ──
    def detect(self, name: str = None) -> Dict[str, dict]:
        """探测启用运行时的可用性；name 为 None 时探测全部"""
        with self._lock:
            targets = [name] if name else list(self._registry.keys())
            for lang in targets:
                meta = self._registry.get(lang)
                if not meta:
                    continue
                cmd = meta.get("cmd", "")
                path = shutil.which(cmd) if cmd else None
                if not path:
                    self._capabilities[lang] = {
                        "available": False,
                        "path": "",
                        "version": "",
                        "reason": f"未找到可执行命令: {cmd}（{meta.get('install_hint', '')}）",
                    }
                    continue
                version = ""
                version_ok = False
                try:
                    flag = meta.get("version_flag", "--version")
                    argv = [path] + flag.split()
                    out = subprocess.run(
                        argv, capture_output=True, text=True, timeout=10,
                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                    )
                    # 命令存在但执行失败 = 假阳性（如 uv trampoline 损坏的 python）
                    version_ok = out.returncode == 0
                    if version_ok:
                        version = (out.stdout or "").strip().splitlines()
                        version = version[0][:80] if version else ""
                except Exception as e:
                    logger.debug("运行时 %s 版本探测失败: %s", lang, e)
                if not version_ok:
                    self._capabilities[lang] = {
                        "available": False,
                        "path": path,
                        "version": "",
                        "reason": f"命令 {cmd} 存在但执行失败（{meta.get('install_hint', '')}）",
                    }
                    continue
                self._capabilities[lang] = {
                    "available": True,
                    "path": path,
                    "version": version,
                    "reason": "",
                }
            return dict(self._capabilities)

    def get_capabilities(self) -> Dict[str, dict]:
        """能力清单（未探测时自动探测一次）"""
        if not self._capabilities:
            self.detect()
        with self._lock:
            return dict(self._capabilities)

    # ── 选择（优雅降级） ──
    def select(self, lang: str) -> dict:
        """选择指定语言的可用运行时

        Returns:
            {"ok": True, "lang":..., "path":..., "version":...}
            或 {"ok": False, "lang":..., "reason": "缺失原因"}
        """
        self.detect(lang)
        cap = self._capabilities.get(lang)
        if not cap:
            return {"ok": False, "lang": lang, "reason": f"运行时 {lang} 未在 runtimes.yaml 登记或未启用"}
        if not cap.get("available"):
            return {"ok": False, "lang": lang, "reason": cap.get("reason", "不可用")}
        return {"ok": True, "lang": lang, "path": cap["path"], "version": cap.get("version", "")}

    # ── 分派执行 ──
    def run(self, lang: str, args: List[str], timeout: int = 60) -> subprocess.CompletedProcess:
        """分派命令到指定语言运行时执行；运行时缺失抛 RuntimeUnavailableError

        Args:
            lang: 语言名（如 python / pwsh / node）
            args: 传给运行时的参数列表（不含解释器本身）
        """
        selected = self.select(lang)
        if not selected["ok"]:
            raise RuntimeUnavailableError(f"[{lang}] {selected['reason']}")
        argv = [selected["path"]] + list(args)
        logger.debug("执行 [%s]: %s", lang, " ".join(argv))
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )


_selector: Optional[RuntimeSelector] = None


def get_runtime_selector() -> RuntimeSelector:
    global _selector
    if _selector is None:
        _selector = RuntimeSelector.get_instance()
    return _selector
