# -*- coding: utf-8 -*-
"""
ModuleIntegrationManager v1.0 — 模块动态配置集成运行时引擎

之前 module_integration.yaml 是静态文档。现在是运行时驱动。

核心能力:
  1. 拓扑排序自动解析 init_order（不再手动写）
  2. 部署 profile 按需加载（minimal/standard/full/embodied/headless）
  3. 启停无需重启（热 enable/disable + 级联激活依赖链）
  4. 延迟加载（import 在首次 get() 时，不在启动时）
  5. 自动发现（扫描 src/ 源码目录，减少手动注册）
  6. 依赖注入（通过 inject_after 在模块间自动注入回调）

架构:
  module_integration.yaml  →  解析  →  拓扑排序  →  profile 过滤
       ↓                                      ↓
  自动发现 scanner          →  合并         加载:
    (文件系统扫描)              ↓              1. 按 layer 顺序
                          ModuleIntegrationManager  2. 按依赖顺序
                              ↓               3. 仅 enabled + profile 匹配
                         module.get("id")      4. 首次访问时才 import
                            直接使用

用法:
  from common.L5_0_core.module_integration import ModuleIntegrationManager

  mgr = ModuleIntegrationManager(profile="standard")
  mgr.boot()                         # 拓扑排序 → 按序初始化各模块 stub
  execution_guard = mgr.get("execution_guard")  # 首次访问, 自动 import
  mgr.enable("grip_force_controller")           # 热启用, 自动级联激活依赖
  mgr.disable("visual_perception_adapter")      # 热停用
  mgr.report()                        # 状态报告
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import importlib
import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.constants.path_constants import resolve

from ._types import ModuleStatus, Profile, ModuleEntry, LoadReport

logger = logging.getLogger("ModuleIntegrationManager")


# ═══════════════════════════════════════════════════════════════
# ModuleIntegrationManager
# ═══════════════════════════════════════════════════════════════

class ModuleIntegrationManager(ToolBase):
    """模块动态配置集成运行时引擎"""

    def __init__(self,
                  config_path: str = None,
                  profile: str = "standard",
                  auto_discover: bool = True,
                  project_root: str = None):
        self._profile = Profile(profile) if not isinstance(profile, Profile) else profile

        if project_root is None:
            project_root = str(Path(__file__).resolve().parents[3])
        self._root = project_root

        if config_path is None:
            config_path = str(resolve('config_root', 'configs') / 'module_integration.yaml')
            # P327: 路由优先，路由不可用则保留原路径（降级）
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed = get_config_path("module_integration", required=False)
                if _routed:
                    config_path = str(_routed)
            except Exception as e:
                logger.debug("__init__ 操作失败: %s", e)
        self._config_path = config_path

        self._modules: Dict[str, ModuleEntry] = {}
        self._auto_discover = auto_discover
        self._booted = False
        self._load_order: List[str] = []

    # ── 配置加载 ─────────────────────────────────────────────

    def boot(self,
              profile: str = None,
              dependencies_only: bool = False) -> LoadReport:
        """启动: 解析YAML → 拓扑排序 → 按需加载

        Args:
          profile: 覆盖默认 profile
          dependencies_only: 仅验证依赖链, 不实际加载模块
        """
        if profile:
            self._profile = Profile(profile)

        t0 = time.perf_counter()
        report = LoadReport()

        # 1. 解析 YAML
        self._parse_yaml()

        # 2. 自动发现
        if self._auto_discover:
            discovered = self._auto_discover_modules()
            report.warnings.append("自动发现 %d 个模块" % discovered
                                     if discovered else "")

        # 3. 按 profile 过滤
        self._filter_by_profile()

        # 4. 拓扑排序
        try:
            order = self._topological_sort()
        except ValueError as e:
            report.warnings.append("拓扑排序失败: %s" % e)
            report.load_time_ms = (time.perf_counter() - t0) * 1000
            return report

        self._load_order = order
        report.init_order = order
        report.total = len(order)

        if dependencies_only:
            report.load_time_ms = (time.perf_counter() - t0) * 1000
            return report

        # 5. 按序加载
        failed_ids: List[str] = []
        for mod_id in order:
            entry = self._modules[mod_id]
            if not entry.enabled:
                report.skipped += 1
                continue

            ok = self._load_module(entry)
            if ok:
                report.loaded += 1
                if entry.status == ModuleStatus.ACTIVE:
                    report.active += 1
            else:
                report.failed += 1
                failed_ids.append(mod_id)

        if failed_ids:
            report.warnings.append("加载失败: %s" % ", ".join(failed_ids[:5]))

        self._booted = True
        report.load_time_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.info("启动完成: %s profile=%s loaded=%d active=%d failed=%d (%.0fms)",
                     "✓" if report.failed == 0 else "✗",
                     self._profile.value, report.loaded, report.active,
                     report.failed, report.load_time_ms)
        return report

    def _parse_yaml(self):
        if not os.path.exists(self._config_path):
            logger.warning("配置文件不存在: %s", self._config_path)
            return

        import yaml
        with open(self._config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        modules_data = data.get("modules", {})
        for name, info in modules_data.items():
            if not isinstance(info, dict):
                continue

            deps = info.get("dependencies", [])
            deps = [d for d in deps if d != "core"]

            self._modules[name] = ModuleEntry(
                id=name,
                module_id=info.get("module_id", ""),
                python_path=info.get("python_path", ""),
                description=info.get("description", ""),
                layer=info.get("layer", "core"),
                dependencies=deps,
                inject_after=info.get("inject_after", {}),
                exports=info.get("exports", []),
                enabled=info.get("enabled", True),
                profiles=info.get("profiles", []),
                config=info.get("config", {}),
            )

    def _filter_by_profile(self):
        """按部署 profile 过滤模块

        profile 规则:
          minimal:  仅 layer=core 且 enabled=true 的核心模块
          standard: minimal + visual_perception + output_validator
          full:      standard + 所有 sensors/hardware
          embodied:  full + robot_arm + grip_force
          headless:  standard - camera - microphone - speaker
        """
        profile = self._profile

        for mod_id, entry in list(self._modules.items()):
            # 如果有显式 profiles 字段, 按字段过滤
            if entry.profiles:
                if profile.value not in entry.profiles:
                    entry.enabled = False
                continue

            # 无显式 profiles, 按规则
            if profile == Profile.MINIMAL:
                if entry.layer not in ("core",):
                    entry.enabled = False

            elif profile == Profile.HEADLESS:
                if any(hw in mod_id for hw in ["camera", "microphone",
                                                  "speaker", "audio"]):
                    entry.enabled = False

            elif profile == Profile.EMBODIED:
                # embodied 可以关闭虚拟传感器
                if "stub" in mod_id and "sensor" in mod_id:
                    entry.enabled = False

    def _topological_sort(self) -> List[str]:
        """Kahn 算法拓扑排序

        按 layer 优先级: core → models → services → visual → execution → utils
        同 layer 内按依赖链排序。
        """
        layer_order = ["core", "models", "cognitive", "model",
                        "service", "services", "visual", "execution",
                        "system", "utils"]

        in_degree: Dict[str, int] = {}
        graph: Dict[str, List[str]] = defaultdict(list)

        for mod_id, entry in self._modules.items():
            if not entry.enabled:
                continue
            if mod_id not in in_degree:
                in_degree[mod_id] = 0
            for dep in entry.dependencies:
                if dep in self._modules and self._modules[dep].enabled:
                    graph[dep].append(mod_id)
                    in_degree[mod_id] = in_degree.get(mod_id, 0) + 1

        # 按 layer 权重排序的优先队列
        def layer_weight(mid: str) -> int:
            layer = self._modules[mid].layer
            try:
                return layer_order.index(layer)
            except ValueError:
                return 99

        queue: List[str] = [m for m, d in in_degree.items() if d == 0]
        queue.sort(key=lambda m: (layer_weight(m), m))

        order: List[str] = []
        while queue:
            current = queue.pop(0)
            order.append(current)

            for neighbor in sorted(graph[current],
                                    key=lambda m: layer_weight(m)):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
                    queue.sort(key=lambda m: layer_weight(m))

        # 检测循环依赖
        unresolved = [m for m, d in in_degree.items() if d > 0]
        if unresolved:
            raise ValueError(
                "循环依赖检测: %s" % ", ".join(unresolved[:10]))

        # 补上未在图中的 enabled 模块 (无依赖的独立模块)
        for mod_id, entry in self._modules.items():
            if entry.enabled and mod_id not in order:
                order.append(mod_id)

        return order

    # ── 模块加载 ─────────────────────────────────────────────

    def _load_module(self, entry: ModuleEntry) -> bool:
        """加载单个模块（仅验证 import 路径，不实例化）"""
        if entry.status in (ModuleStatus.ACTIVE, ModuleStatus.DISABLED):
            return True

        t0 = time.perf_counter()
        entry.status = ModuleStatus.LOADING

        try:
            if entry.python_path:
                importlib.import_module(entry.python_path)
            entry.status = ModuleStatus.ACTIVE
        except Exception as e:
            entry.status = ModuleStatus.ERROR
            entry.load_error = str(e)[:120]
            logger.warning("模块加载失败 %s: %s", entry.id,
                            str(e)[:80])
            return False
        finally:
            entry.load_time_ms = round((time.perf_counter() - t0) * 1000, 1)

        return True

    def get(self, module_id: str) -> Any:
        """延迟导入: 首次访问才真正 import + 实例化

        这是核心性能优化 — 不在启动时加载全部模块。
        """
        entry = self._modules.get(module_id)
        if entry is None:
            # 尝试通过 python_path 查找
            for mid, e in self._modules.items():
                if e.module_id == module_id or module_id in e.exports:
                    entry = e
                    break
        if entry is None:
            return None

        # 已加载实例
        if entry.instance is not None:
            return entry.instance

        # 未加载 → 尝试 import
        if entry.status != ModuleStatus.ACTIVE:
            if not self._load_module(entry):
                return None

        # 尝试实例化
        try:
            mod = importlib.import_module(entry.python_path)
            for exp in entry.exports:
                if hasattr(mod, exp):
                    cls = getattr(mod, exp)
                    if isinstance(cls, type):
                        entry.instance = cls()
                        return entry.instance
            return mod
        except Exception as e:
            entry.load_error = str(e)[:120]
            return None

    def get_all(self, layer: str = None) -> List[ModuleEntry]:
        entries = list(self._modules.values())
        if layer:
            entries = [e for e in entries if e.layer == layer]
        return sorted(entries, key=lambda e: e.id)

    # ── 热启用/停用 ──────────────────────────────────────────

    def enable(self, module_id: str) -> bool:
        """热启用模块 + 级联激活全部依赖"""
        entry = self._modules.get(module_id)
        if not entry:
            return False

        entry.enabled = True

        # 级联激活依赖链
        for dep_id in entry.dependencies:
            if dep_id in self._modules:
                dep = self._modules[dep_id]
                if not dep.enabled:
                    dep.enabled = True
                    self._load_module(dep)

        self._load_module(entry)
        return entry.status == ModuleStatus.ACTIVE

    def disable(self, module_id: str) -> bool:
        """热停用模块（检查下游依赖）"""
        entry = self._modules.get(module_id)
        if not entry:
            return False

        # 检查是否有其他 enabled 模块依赖它
        downstream = [mid for mid, e in self._modules.items()
                       if e.enabled and module_id in e.dependencies]
        if downstream:
            logger.warning("无法停用 %s: 被 %s 依赖",
                            module_id, ", ".join(downstream[:5]))
            return False

        entry.enabled = False
        entry.status = ModuleStatus.DISABLED
        entry.instance = None
        return True

    def reload(self, module_id: str) -> bool:
        """热重载模块"""
        entry = self._modules.get(module_id)
        if not entry:
            return False

        was_enabled = entry.enabled
        entry.enabled = False
        entry.instance = None
        entry.status = ModuleStatus.UNLOADED

        entry.enabled = was_enabled
        return self._load_module(entry)

    # ── 自动发现 ─────────────────────────────────────────────

    def _auto_discover_modules(self) -> int:
        """扫描 src/ 源码目录树, 自动发现未注册模块（真实子目录由扫描配置提供）"""
        src_dir = str(resolve('src_root', 'src'))
        if not os.path.exists(src_dir):
            return 0

        discovered = 0
        for layer in ["core", "models", "services", "utils", "pipelines"]:
            scan_dir = os.path.join(src_dir, layer)
            if not os.path.exists(scan_dir):
                continue
            for fname in sorted(os.listdir(scan_dir)):
                if not fname.endswith(".py") or fname.startswith("_"):
                    continue
                mod_name = fname[:-3]
                if mod_name in self._modules:
                    continue

                py_path = "tiandao." + layer + "." + mod_name
                entry = ModuleEntry(
                    id=mod_name,
                    module_id=py_path,
                    python_path=py_path,
                    description="自动发现",
                    layer="core",
                    auto_discovered=True,
                )
                self._modules[mod_name] = entry
                discovered += 1

        return discovered

    # ── 依赖注入 ─────────────────────────────────────────────

    def inject_all(self) -> int:
        """执行所有模块的 inject_after 回调

        例如:
          execution_guard.inject_after:
            grip_force_controller: "set_grip_params"
          → 在 grip_force_controller 加载后, 调用
            execution_guard.set_grip_params()

        inject_after 格式:
          {target_module: "method_name"}
        """
        injected = 0
        for mod_id, entry in self._modules.items():
            if not entry.enabled or not entry.inject_after:
                continue

            source = self.get(mod_id)
            if source is None:
                continue

            for target_id, method_name in entry.inject_after.items():
                target = self.get(target_id)
                if target is None:
                    continue

                method = getattr(source, method_name, None)
                if callable(method):
                    try:
                        method(target)
                        injected += 1
                        logger.debug("注入: %s.%s(← %s)",
                                       mod_id, method_name, target_id)
                    except Exception as e:
                        logger.warning("注入失败 %s.%s: %s",
                                        mod_id, method_name, str(e)[:60])

        return injected

    # ── 状态报告 ─────────────────────────────────────────────

    def report(self) -> Dict[str, Any]:
        layers: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"active": 0, "disabled": 0, "error": 0,
                      "unloaded": 0})

        for entry in self._modules.values():
            l = layers[entry.layer]
            if entry.status == ModuleStatus.ACTIVE:
                l["active"] += 1
            elif entry.status == ModuleStatus.DISABLED:
                l["disabled"] += 1
            elif entry.status == ModuleStatus.ERROR:
                l["error"] += 1
            else:
                l["unloaded"] += 1

        total_active = sum(l["active"] for l in layers.values())
        total = sum(
            sum(l.values()) for l in layers.values())

        return {
            "profile": self._profile.value,
            "booted": self._booted,
            "modules_total": total,
            "modules_active": total_active,
            "auto_discovered": sum(1 for e in self._modules.values()
                                    if e.auto_discovered),
            "layers": dict(layers),
            "errors": [{"id": e.id, "error": e.load_error}
                        for e in self._modules.values()
                        if e.status == ModuleStatus.ERROR],
        }

    def summary(self) -> str:
        r = self.report()
        lines = [
            "Profile: %s | Booted: %s | %d/%d active | 自动发现: %d" % (
                r["profile"], r["booted"],
                r["modules_active"], r["modules_total"],
                r["auto_discovered"]),
        ]
        for layer, stats in sorted(r["layers"].items()):
            lines.append("  %-12s active=%d disabled=%d error=%d" % (
                layer, stats["active"], stats["disabled"],
                stats["error"]))

        if r["errors"]:
            lines.append("错误:")
            for e in r["errors"][:3]:
                lines.append("  %s: %s" % (e["id"], e["error"][:50]))

        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# 全局单例
# ═══════════════════════════════════════════════════════════════

_INSTANCE: Optional[ModuleIntegrationManager] = None


def get_manager(profile: str = "standard") -> ModuleIntegrationManager:
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = ModuleIntegrationManager(profile=profile)
        _INSTANCE.boot()
    return _INSTANCE


__all__ = [
    "ModuleIntegrationManager", "ModuleEntry", "ModuleStatus",
    "Profile", "LoadReport", "get_manager",
]
