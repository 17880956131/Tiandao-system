# -*- coding: utf-8 -*-
"""插件包装器 — 子进程 / 远程 / 懒加载实现

下沉到 L3_0_foundation 以消除 L2→L5 反向依赖。
这些包装器仅依赖 stdlib (subprocess/urllib/importlib) + AlgorithmPlugin 基类，
属于跨层共享的基础设施，无业务逻辑。
"""
from __future__ import annotations

import importlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
import subprocess
import time
import urllib.request
import urllib.error
from typing import Any, Dict, Optional

from common.L3_0_base.base.plugin.plugin import (
    AlgorithmPlugin,
    PluginContext,
)

logger = logging.getLogger("AlgorithmPlugin")


class SubprocessPluginWrapper(AlgorithmPlugin):
    """子进程插件包装器 — 通过 HTTP 与独立进程通信"""

    def __init__(self, plugin_id="", command="", port=None,
                 phase="learn", priority=50):
        self.plugin_id = plugin_id
        self.command = command
        if port is None:
            try:
                from common.L1_0_definitions.constants.path_constants import config_get
                port = config_get('server', 'port', default=5000)
            except Exception:
                port = 5000
        self.port = port
        self.phase = phase
        self.priority = priority
        self._proc = None

    def health_check(self) -> bool:
        if not self.command:
            return False
        if self._proc is None or self._proc.poll() is not None:
            try:
                self._proc = subprocess.Popen(
                    self.command, shell=True,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                # [P484] 父死子亡：插件子进程 Assign 到主进程 Job Object，
                # 主进程死亡时系统自动终止插件，防止悬空直连系统/硬件。
                try:
                    from common.L3_0_base.os_abstraction import get_os_adapter
                    get_os_adapter()._assign_to_job(self._proc)
                except Exception as e:
                    logger.debug("health_check 操作失败: %s", e)
                for _ in range(10):
                    time.sleep(0.5)
                    if self._proc.poll() is not None:
                        return False
                    if self._http_ready():
                        return True
                return self._proc.poll() is None
            except Exception:
                return False
        if self._proc.poll() is not None:
            return False
        return self._http_ready()

    def _http_ready(self) -> bool:
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:%d/plugin" % self.port, method="HEAD")
            urllib.request.urlopen(req, timeout=1)
            return True
        except Exception:
            return False

    def close(self):
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        self._proc = None

    def on_perceive(self, perception, ctx):
        return perception

    def on_verify_output(self, report, action, ctx):
        return report

    def on_learn(self, output_vr, cognitive, action, ctx):
        self._ensure_running()
        self._proc.sendline(json.dumps({"action": "learn"}))

    def on_post_action(self, result, ctx):
        return result

    def execute(self, input_data, ctx):
        self.health_check()
        payload = json.dumps({
            "input": str(input_data)[:2000]})
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:%d/plugin" % self.port,
                data=payload.encode("utf-8"),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"status": "error", "message": str(e)[:200]}


class RemotePluginWrapper(AlgorithmPlugin):
    """远程插件包装器 — 通过 HTTP 与远程服务通信"""

    def __init__(self, plugin_id="", url="", phase="learn", priority=50):
        self.plugin_id = plugin_id
        self.url = url
        self.phase = phase
        self.priority = priority

    def health_check(self) -> bool:
        if not self.url:
            return False
        try:
            req = urllib.request.Request(self.url, method="HEAD")
            urllib.request.urlopen(req, timeout=5)
            return True
        except Exception:
            return False

    def on_perceive(self, perception, ctx):
        return perception

    def on_verify_output(self, report, action, ctx):
        return report

    def on_learn(self, output_vr, cognitive, action, ctx):
        try:
            payload = json.dumps({"action": "learn", "cognitive": type(cognitive).__name__})
            req = urllib.request.Request(
                self.url, data=payload.encode("utf-8"),
                headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10)
        except Exception as e:
            logger.debug("on_learn 操作失败: %s", e)

    def on_post_action(self, result, ctx):
        return result

    def execute(self, input_data, ctx):
        payload = json.dumps({
            "input": str(input_data)[:2000]})
        try:
            req = urllib.request.Request(
                self.url, data=payload.encode("utf-8"),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"status": "error", "message": str(e)[:200]}


class _LazyPluginStub(AlgorithmPlugin):
    """懒加载插件桩 — 首次调用时按需加载真实实现"""

    def __init__(self, module="", class_name="", plugin_id="",
                 phase="learn", priority=50, weight_paths=None):
        self.plugin_id = plugin_id
        self.phase = phase
        self.priority = priority
        self._module = module
        self._class_name = class_name
        self._weight_paths = weight_paths or {}
        self._real: Optional[AlgorithmPlugin] = None
        self._load_failed = False

    def _ensure_loaded(self):
        if self._load_failed:
            return None
        if self._real is not None:
            return self._real
        try:
            mod = importlib.import_module(self._module)
            cls = getattr(mod, self._class_name)
            self._real = cls()
            self._real.phase = self.phase
            self._real.priority = self.priority
        except Exception:
            self._load_failed = True
            return None
        return self._real

    def on_perceive(self, perception, ctx):
        a = self._ensure_loaded()
        return a.on_perceive(perception, ctx) if a else perception

    def on_verify_output(self, report, action, ctx):
        a = self._ensure_loaded()
        return a.on_verify_output(report, action, ctx) if a else report

    def on_learn(self, output_vr, cognitive, action, ctx):
        a = self._ensure_loaded()
        if a:
            a.on_learn(output_vr, cognitive, action, ctx)

    def on_post_action(self, result, ctx):
        a = self._ensure_loaded()
        return a.on_post_action(result, ctx) if a else result


__all__ = [
    "SubprocessPluginWrapper",
    "RemotePluginWrapper",
    "_LazyPluginStub",
]
