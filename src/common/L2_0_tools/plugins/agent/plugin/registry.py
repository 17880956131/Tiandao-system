# -*- coding: utf-8 -*-
"""算法插件注册表 — 可插拔模型组件管理系统 (re-export shell)

核心类型已拆分到 _plugin_core.py，本文件保留 PluginManager + 别名。
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import importlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.strict_init import handle_init_error
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
except ImportError as e:
    logger.debug("模块操作失败: %s", e)

_PLUGIN_TYPES_CACHE: dict = {}

def __getattr__(name: str):
    if name in ("PluginContext", "AlgorithmPlugin", "SubprocessPluginWrapper",
                "RemotePluginWrapper", "_LazyPluginStub"):
        if name not in _PLUGIN_TYPES_CACHE:
            try:
                _mod = __import__(
                    "common.L4_0_engines.plugins.strip.rcnn.plugin",
                    fromlist=[name])
                _PLUGIN_TYPES_CACHE[name] = getattr(_mod, name)
            except ImportError:
                raise AttributeError(
                    f"无法加载 L4 plugin 类型 '{name}'，"
                    f"请确保 common.L4_0_engines.plugins.strip.rcnn.plugin 可用"
                ) from None
        return _PLUGIN_TYPES_CACHE[name]
    if name == "AgentContext":
        return __getattr__("PluginContext")
    if name == "CognitiveAgentPlugin":
        return __getattr__("AlgorithmPlugin")
    if name == "SubprocessAgentWrapper":
        return __getattr__("SubprocessPluginWrapper")
    if name == "RemoteAgentWrapper":
        return __getattr__("RemotePluginWrapper")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

logger = logging.getLogger("AlgorithmPlugin")


class PluginManager(ToolBase):
    def __init__(self, config_path: str = ""):
        self._plugins: Dict[str, AlgorithmPlugin] = {}
        self._by_phase: Dict[str, List[AlgorithmPlugin]] = {
            "perceive": [], "verify": [], "learn": [], "post_action": [],
        }
        self._capability_map: Dict[str, List[str]] = {}
        self._plugin_caps: Dict[str, List[str]] = {}
        self._unavailable: set = set()
        self._plugins_dir = str(
            PROJECT_ROOT / "src" / "tiandao" / "plugins")
        self._config_path = config_path or str(
            PROJECT_ROOT
            / "configs" / "plugins.yaml")
        # P327: 路由优先，路由不可用则保留原路径（降级）
        if not config_path:
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed = get_config_path("plugins", required=False)
                if _routed:
                    self._config_path = _routed
            except Exception as e:  # noqa: BLE001
                handle_init_error("plugin_registry", e, logger=logger)
                logger.debug("__init__ 操作失败: %s", e)
        self._loaded = False
        self._fallback_on_error = True
        self._default_timeout = 30
        self._max_retries = 2
        self._health_check_enabled = True

    def discover(self) -> int:
        added = 0
        plugins_path = Path(self._plugins_dir)
        if not plugins_path.exists():
            plugins_path.mkdir(parents=True, exist_ok=True)
            init_file = plugins_path / "__init__.py"
            if not init_file.exists():
                init_file.write_text(
                    "# Tiandao 算法插件目录\n"
                    "# 每个 plugin_*.py 文件会自动被发现和注册\n",
                    encoding="utf-8")
            return 0

        config_added = self._load_from_config()
        added += config_added

        for fpath in sorted(plugins_path.glob("plugin_*.py")):
            if fpath.name.startswith("_"):
                continue
            try:
                mod_name = "tiandao.plugins.%s" % fpath.stem
                mod = importlib.import_module(mod_name)
                for attr_name in dir(mod):
                    obj = getattr(mod, attr_name)
                    if not isinstance(obj, type):
                        continue
                    if not issubclass(obj, AlgorithmPlugin):
                        continue
                    if obj is AlgorithmPlugin:
                        continue
                    if hasattr(obj, "validate") and not obj.validate():
                        continue
                    try:
                        instance = obj()
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("plugin_registry", e, logger=logger)
                        continue
                    if not instance.enabled:
                        continue
                    self.register(instance)
                    added += 1
            except Exception as e:  # noqa: BLE001
                handle_init_error("plugin_registry", e, logger=logger)
                logger.warning("加载插件文件失败 %s: %s",
                               fpath.name, str(e)[:80])

        self._sort_by_priority()
        self._loaded = True
        return added

    def _load_config(self) -> dict:
        import yaml
        cfg_path = Path(self._config_path)
        if not cfg_path.exists():
            return {}
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _load_from_config(self) -> int:
        added = 0
        cfg = self._load_config()
        defaults = cfg.get("defaults", {})
        self._fallback_on_error = defaults.get("fallback_on_error", True)
        self._default_timeout = defaults.get("timeout_seconds", 30)
        self._max_retries = defaults.get("max_retries", 2)
        self._health_check_enabled = defaults.get("health_check_enabled", True)

        for entry in cfg.get("plugins", []):
            if not entry.get("enabled", True):
                continue
            ptype = entry.get("type", "local")
            pid = entry.get("id", entry.get("name", ""))
            try:
                if ptype == "local":
                    plugin = self._load_local(entry)
                elif ptype == "subprocess":
                    plugin = self._load_subprocess(entry)
                elif ptype == "remote":
                    plugin = self._load_remote(entry)
                else:
                    continue
                if plugin is not None:
                    plugin.phase = entry.get("phase", plugin.phase)
                    plugin.priority = entry.get("priority", plugin.priority)
                    plugin.requires = list(entry.get("requires", []))
                    plugin.conflicts_with = list(entry.get("conflicts_with", []))
                    plugin.max_memory_mb = entry.get("max_memory_mb", 0)
                    plugin.standalone = entry.get("standalone", False)

                    caps = entry.get("capabilities", [])
                    self._plugin_caps[pid] = caps

                    health_ok = True
                    if self._health_check_enabled:
                        weight_paths = entry.get("weight_paths", {})
                        health_ok = self._health_check_plugin(
                            pid, weight_paths)

                    if health_ok:
                        self.register(plugin)
                        added += 1
                    else:
                        logger.warning(
                            "插件 %s 健康检查未通过，跳过实例化", pid)
                        self._unavailable.add(pid)

                    for cap in caps:
                        self._capability_map.setdefault(
                            cap, []).append(pid)

            except Exception as e:  # noqa: BLE001
                handle_init_error("plugin_registry", e, logger=logger)
                logger.warning("从配置加载插件 %s 失败: %s",
                               pid, str(e)[:80])
                self._unavailable.add(pid)

        for cap_list in self._capability_map.values():
            cap_list.sort(key=lambda n: (
                0 if n in self._plugins else 1,
                self._plugins[n].priority if n in self._plugins else 9999))

        return added

    def _load_local(self, entry):
        mod_name = entry.get("module", "")
        cls_name = entry.get("class", "")
        if not mod_name or not cls_name:
            return None
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name)
        except Exception as e:  # noqa: BLE001
            handle_init_error("plugin_registry", e, logger=logger)
            return None

        if issubclass(cls, AlgorithmPlugin):
            try:
                inst = cls()
                if hasattr(inst, "initialize"):
                    try:
                        inst.initialize(entry.get("config", {}))
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("plugin_registry", e, logger=logger)
                        import traceback; import logging
                        get_logger().debug('skip: %s', traceback.format_exc()[-120:])
                return inst
            except Exception as e:  # noqa: BLE001
                handle_init_error("plugin_registry", e, logger=logger)
                return _LazyPluginStub(
                    module=mod_name, class_name=cls_name,
                    plugin_id=entry.get("id", entry.get("name", "")),
                    phase=entry.get("phase", "learn"),
                    priority=entry.get("priority", 50),
                    weight_paths=entry.get("weight_paths", {}))
        else:
            return _LazyPluginStub(
                module=mod_name, class_name=cls_name,
                plugin_id=entry.get("id", entry.get("name", "")),
                phase=entry.get("phase", "learn"),
                priority=entry.get("priority", 50),
                weight_paths=entry.get("weight_paths", {}))

    def _load_subprocess(self, entry):
        return SubprocessPluginWrapper(
            plugin_id=entry.get("id", entry.get("name", "subprocess")),
            command=entry.get("command", ""),
            port=entry.get("port", 5000),
            phase=entry.get("phase", "learn"),
            priority=entry.get("priority", 50))

    def _load_remote(self, entry):
        return RemotePluginWrapper(
            plugin_id=entry.get("id", entry.get("name", "remote")),
            url=entry.get("url", ""),
            phase=entry.get("phase", "learn"),
            priority=entry.get("priority", 50))

    def register(self, plugin: AlgorithmPlugin):
        pid = plugin.plugin_id
        if pid in self._plugins:
            return

        cls_key = f"{plugin.__class__.__module__}.{plugin.__class__.__qualname__}"
        for existing in self._plugins.values():
            existing_key = f"{existing.__class__.__module__}.{existing.__class__.__qualname__}"
            if existing_key == cls_key:
                return

        declared = getattr(plugin, "compatible_core_versions", [])
        if declared:
            try:
                from common.L4_0_engines.infra.core_versioning import (
                    CoreVersion, wrap_plugin_with_adapters)
                current_ver = CoreVersion.from_config()
                if current_ver is not None:
                    wrapped = wrap_plugin_with_adapters(
                        plugin, declared, current_ver)
                    if wrapped is None:
                        logger.warning(
                            "插件 %s 不支持核心 v%s — 跳过",
                            pid, current_ver)
                        self._unavailable.add(pid)
                        return
                    if wrapped is not plugin:
                        plugin = wrapped
            except Exception as e:  # noqa: BLE001
                handle_init_error("plugin_registry", e, logger=logger)
                logger.debug("核心版本适配检查跳过: %s", str(e)[:60])

        conflicts = self._check_conflicts(plugin)
        if conflicts:
            conflict_names = ["%s (%s)" % (cid, reason)
                               for cid, reason in conflicts]
            logger.warning("插件 %s 与已注册插件冲突，跳过: %s",
                           pid, ", ".join(conflict_names))
            self._unavailable.add(pid)
            return

        if not self._enforce_memory_limits(plugin):
            self._unavailable.add(pid)
            return

        self._plugins[pid] = plugin
        phase_list = self._by_phase.get(plugin.phase)
        if phase_list is not None:
            phase_list.append(plugin)

    def unregister(self, plugin_id: str) -> bool:
        plugin = self._plugins.pop(plugin_id, None)
        if plugin is None:
            return False
        phase_list = self._by_phase.get(plugin.phase, [])
        if plugin in phase_list:
            phase_list.remove(plugin)
        return True

    def _sort_by_priority(self):
        for lst in self._by_phase.values():
            lst.sort(key=lambda a: a.priority)

    def _check_conflicts(self, plugin: AlgorithmPlugin) -> list:
        conflicts = []
        pid = plugin.plugin_id
        for other_id, other in self._plugins.items():
            if other_id == pid:
                continue
            if pid in getattr(other, "conflicts_with", []):
                conflicts.append((other_id, "被 %s 标记为互斥" % other_id))
            if other_id in getattr(plugin, "conflicts_with", []):
                conflicts.append((other_id, "与 %s 互斥" % other_id))
        same_phase = self._by_phase.get(plugin.phase, [])
        for other in same_phase:
            if other.plugin_id == pid:
                continue
            if getattr(plugin, "standalone", False):
                conflicts.append((other.plugin_id,
                                   "%s 是独立模式，不能与其他插件共存" % pid))
            if getattr(other, "standalone", False):
                conflicts.append((other.plugin_id,
                                   "%s 是独立模式，与 %s 互斥" % (
                                       other.plugin_id, pid)))
        return conflicts

    def _build_dag(self, phase: str) -> List[str]:
        plugins = self._by_phase.get(phase, [])
        has_deps = any(getattr(p, "requires", []) for p in plugins)
        if not has_deps:
            return [p.plugin_id for p in plugins]

        in_degree: Dict[str, int] = {}
        adjacency: Dict[str, List[str]] = {}

        for p in plugins:
            pid = p.plugin_id
            if pid not in in_degree:
                in_degree[pid] = 0
            if pid not in adjacency:
                adjacency[pid] = []

        for p in plugins:
            pid = p.plugin_id
            for req in getattr(p, "requires", []):
                if req in in_degree:
                    adjacency.setdefault(req, []).append(pid)
                    in_degree[pid] += 1
                else:
                    logger.warning(
                        "插件 %s 依赖 %s 但 %s 未注册，跳过依赖边",
                        pid, req, req)

        queue = [pid for pid, deg in in_degree.items() if deg == 0]
        result = []
        while queue:
            queue.sort(key=lambda pid: self._plugins[pid].priority
                        if pid in self._plugins else 999)
            node = queue.pop(0)
            result.append(node)
            for neighbor in adjacency.get(node, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(result) != len(plugins):
            missing = [p.plugin_id for p in plugins
                        if p.plugin_id not in result]
            logger.warning("插件依赖 DAG 存在循环: %s", missing)
            result.extend(missing)

        return result

    def _enforce_memory_limits(self, plugin: AlgorithmPlugin) -> bool:
        limit_mb = getattr(plugin, "max_memory_mb", 0)
        if limit_mb <= 0:
            return True
        try:
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读可用内存（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                _avail = (_st[1] / (1024 * 1024)) if _st else float("inf")
            else:
                import psutil
                _avail = psutil.virtual_memory().available / (1024 * 1024)
            if _avail < limit_mb:
                logger.warning(
                    "插件 %s 需要 %dMB 但仅剩 %.0fMB，拒绝加载",
                    plugin.plugin_id, limit_mb, _avail)
                return False
        except ImportError as e:
            logger.debug("_enforce_memory_limits 操作失败: %s", e)
        return True

    def get_by_phase(self, phase: str) -> List[AlgorithmPlugin]:
        return self._by_phase.get(phase, [])

    def get(self, plugin_id: str) -> Optional[AlgorithmPlugin]:
        return self._plugins.get(plugin_id)

    def call_plugin(self, plugin_id: str, *args, **kwargs):
        plugin = self._plugins.get(plugin_id)
        if plugin is None:
            return None
        for attempt in range(self._max_retries + 1):
            try:
                if hasattr(plugin, "execute"):
                    return plugin.execute(*args, **kwargs)
            except Exception:
                if attempt < self._max_retries:
                    time.sleep(0.3)
                continue
        return None

    def dispatch(self, phase: str, hook: str, *args, **kwargs):
        dag_order = self._build_dag(phase)
        first_arg = args[0] if args else None
        for pid in dag_order:
            plugin = self._plugins.get(pid)
            if plugin is None or not plugin.enabled:
                continue
            method = getattr(plugin, hook, None)
            if method is None:
                continue
            base = getattr(AlgorithmPlugin, hook, None)
            if method.__func__ is base:
                continue

            if getattr(plugin, "standalone", False):
                logger.debug("插件 %s 在独立模式，跳过链式调用", pid)
                continue

            try:
                result = method(*args, **kwargs)
                if result is not None:
                    first_arg = result
                    if len(args) > 0:
                        args = (result,) + args[1:]
            except Exception as e:
                logger.warning("插件 %s.%s 异常: %s", pid, hook, str(e)[:120])
                if not self._fallback_on_error:
                    raise
        return first_arg

    def list_plugins(self) -> List[dict]:
        result = []
        for phase in ("perceive", "verify", "learn", "post_action"):
            for p in self._by_phase.get(phase, []):
                result.append(p.get_manifest())
        return result

    def report(self) -> dict:
        return {
            "loaded": self._loaded,
            "total_plugins": len(self._plugins),
            "by_phase": {
                phase: [
                    {"id": p.plugin_id, "priority": p.priority,
                     "hooks": list(p._hook_map.keys())
                     if hasattr(p, "_hook_map") else []}
                    for p in self._by_phase[phase]
                ]
                for phase in self._by_phase
            },
            "unavailable": sorted(self._unavailable),
            "capabilities": {
                cap: names for cap, names in self._capability_map.items()
            },
        }

    def _health_check_plugin(self, plugin_id: str, weight_paths: dict) -> bool:
        if not weight_paths:
            return True
        project_root = Path(self._config_path).parent.parent
        for role, path in weight_paths.items():
            full = project_root / path
            if not full.exists():
                logger.debug("插件 %s 权重缺失: %s", plugin_id, path)
                return False
        return True

    def call_capability(self, capability: str, hook: str,
                         *args, **kwargs) -> dict:
        candidates = self._capability_map.get(capability, [])

        if not candidates:
            return {"status": "error",
                    "message": "无插件支持能力 '%s'" % capability,
                    "fallback": "可用能力: %s" % sorted(self._capability_map.keys())}

        if args:
            first_arg = args[0]
        else:
            first_arg = kwargs.get("perception") or kwargs.get("input")

        tried = []
        for pid in candidates:
            if pid in self._unavailable:
                tried.append("%s (权重/依赖缺失)" % pid)
                continue
            plugin = self._plugins.get(pid)
            if plugin is None:
                tried.append("%s (未注册)" % pid)
                continue

            method = getattr(plugin, hook, None)
            if method is None:
                tried.append("%s (无方法 %s)" % (pid, hook))
                continue

            base = getattr(AlgorithmPlugin, hook, None)
            if method.__func__ is base:
                try:
                    result = method(*args, **kwargs)
                    if result is not None and result is not args[0]:
                        return {"status": "success", "data": result,
                                "plugin": pid}
                    return {"status": "success", "data": first_arg,
                            "plugin": pid}
                except Exception as e:
                    tried.append("%s (异常: %s)" % (pid, str(e)[:40]))
                    if self._fallback_on_error:
                        self._unavailable.add(pid)
                        continue
                    return {"status": "error",
                            "message": "插件 %s 异常: %s" % (
                                pid, str(e)[:80]),
                            "chain": tried}
                continue

            try:
                result = method(*args, **kwargs)
                if result is not None:
                    return {"status": "success", "data": result,
                            "plugin": pid}
                return {"status": "success", "data": first_arg,
                        "plugin": pid}
            except Exception as e:
                tried.append("%s (异常: %s)" % (pid, str(e)[:40]))
                if self._fallback_on_error:
                    self._unavailable.add(pid)
                    continue
                return {"status": "error",
                        "message": "插件 %s 异常: %s" % (
                            pid, str(e)[:80]),
                        "chain": tried}

        return {
            "status": "degraded",
            "message": "能力 '%s' 所有 %d 个候选均不可用" % (
                capability, len(candidates)),
            "chain": tried,
            "suggestion": "权重文件可能缺失，运行 GET /plugins/health"}

    def health_scan(self) -> dict:
        self._unavailable.clear()
        cfg = self._load_config()
        recovered, still_down = [], []
        for entry in cfg.get("plugins", []):
            if not entry.get("enabled", True):
                continue
            pid = entry.get("id", entry.get("name", ""))
            if self._health_check_plugin(pid, entry.get("weight_paths", {})):
                if pid not in self._plugins:
                    self._unavailable.discard(pid)
                    recovered.append(pid)
            else:
                self._unavailable.add(pid)
                still_down.append(pid)
        for pid in list(self._unavailable):
            if not any(
                e.get("id", e.get("name")) == pid
                for e in cfg.get("plugins", [])):
                self._unavailable.discard(pid)
        return {
            "total": len(cfg.get("plugins", [])),
            "available": len(self._plugins),
            "unavailable": sorted(self._unavailable),
            "recovered": recovered,
            "still_down": still_down,
        }


AgentScheduler = type("AgentScheduler", (PluginManager,), {})
AgentPluginRegistry = AgentScheduler

__all__ = [
    "PluginManager",
    "AgentScheduler",
    "AgentPluginRegistry"
]








