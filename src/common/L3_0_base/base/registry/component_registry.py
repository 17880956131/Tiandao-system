# -*- coding: utf-8 -*-
"""ComponentRegistry — 组件自注册 + 能力声明 + 自动接线

终结"组件沉默孤立"的核心机制:
  1. @component 装饰器 — 类在定义时自动注册到全局注册表
  2. ComponentRegistry — 单例注册中心，按能力查询
  3. AutoWire — 启动时自动匹配 requires→provides 并注入依赖

设计原则:
  - 零手动YAML: 组件的存在即注册 (import即生效)
  - 能力声明: provides/requires 让系统知道每个组件做什么、需要什么
  - 自动接线: 系统启动时读取注册表 → 拓扑排序 → 按需实例化
  - 延迟失败: 依赖不可用时标记为 degraded, 不阻断启动

使用:
  from common.L4_0_engines.infra.component_set.component_registry import (
      component,
      ComponentRegistry
  )

  @component(provides=["object_detection"], requires=["camera/rgb"])
  class YoloDetector:
      def __init__(self, camera_feed=None):
          self.camera = camera_feed

  # 系统启动:
  registry = ComponentRegistry.get_instance()
  registry.discover_all()               # 扫描所有已导入组件
  registry.auto_wire(target=my_system)   # 自动构造依赖树并注入
"""

from __future__ import annotations
from common.L3_0_base.base.module.module import BaseModule

import importlib
import inspect
import logging
import os
import pkgutil
import threading
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Type, Union

from common.L3_0_base.base.singleton.singleton import BaseSingleton
from common.L4_0_engines.infra.component_set._types import ComponentStatus, ComponentEntry

logger = logging.getLogger("ComponentRegistry")
_l = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# ComponentRegistry 单例
# ═══════════════════════════════════════════════════════════

class ComponentRegistry(BaseSingleton):
    def _on_init(self):
        self._lock = threading.RLock()
        self._registry: Dict[str, ComponentEntry] = {}
        self._by_provides: Dict[str, List[str]] = defaultdict(list)
        self._by_layer: Dict[str, List[str]] = defaultdict(list)
        self._init_order: List[str] = []
        self._booted = False

    # ── 注册 ──

    def register(self, cls: Type, **kwargs) -> ComponentEntry:
        name = kwargs.pop("name", cls.__name__)
        module_path = kwargs.pop("module_path", cls.__module__ + "." + cls.__qualname__)
        provides = list(kwargs.pop("provides", []))
        requires = list(kwargs.pop("requires", []))
        priority = kwargs.pop("priority", 100)
        layer = kwargs.pop("layer", "core")

        with self._lock:
            entry = ComponentEntry(
                cls=cls, name=name, module_path=module_path,
                provides=provides, requires=requires,
                priority=priority, layer=layer)
            self._registry[name] = entry
            self._by_layer[layer].append(name)
            for cap in provides:
                self._by_provides[cap].append(name)
            logger.debug("📋 REGISTER: %s provides=%s requires=%s",
                         name, provides, requires)
            return entry

    # ── 实例注册（P174统一注册表：同时支持类和实例）──

    def register_instance(self, instance, name=None, **kwargs):
        """直接注册组件实例，供WholeBrainTrainingEngine发现"""
        if name is None:
            if hasattr(instance, "get_component_name"):
                try:
                    name = instance.get_component_name()
                except Exception:
                    name = type(instance).__name__
            else:
                name = type(instance).__name__

        cls = type(instance)
        with self._lock:
            if name in self._registry:
                entry = self._registry[name]
                entry.instance = instance
                if hasattr(entry, 'status'):
                    entry.status = ComponentStatus.INSTANTIATED
                logger.debug("REGISTER_INSTANCE(update): %s", name)
                return entry

            provides = list(kwargs.pop("provides", []))
            requires = list(kwargs.pop("requires", []))
            priority = kwargs.pop("priority", 100)
            layer = kwargs.pop("layer", "core")
            module_path = cls.__module__ + "." + cls.__qualname__

            entry = ComponentEntry(
                cls=cls, name=name, module_path=module_path,
                provides=provides, requires=requires,
                priority=priority, layer=layer)
            entry.instance = instance
            if hasattr(entry, 'status'):
                entry.status = ComponentStatus.INSTANTIATED

            self._registry[name] = entry
            self._by_layer[layer].append(name)
            for cap in provides:
                self._by_provides[cap].append(name)

            logger.debug("REGISTER_INSTANCE: %s", name)
            return entry

    def get_all_instances(self):
        """获取所有已注册的组件实例"""
        with self._lock:
            return {
                name: entry.instance
                for name, entry in self._registry.items()
                if getattr(entry, 'instance', None) is not None
            }

    def get_component_instance(self, name):
        """根据名称获取组件实例"""
        entry = self._registry.get(name)
        if entry and getattr(entry, 'instance', None) is not None:
            return entry.instance
        return None

    # ── 查询 ──

    def find_by_provides(self, capability: str) -> List[ComponentEntry]:
        names = self._by_provides.get(capability, [])
        return [self._registry[n] for n in names if n in self._registry]

    def find_by_requires(self, capability: str) -> List[ComponentEntry]:
        return [e for e in self._registry.values()
                if capability in e.requires]

    def get_entry(self, name: str) -> Optional[ComponentEntry]:
        return self._registry.get(name)

    def list_all(self) -> List[ComponentEntry]:
        return list(self._registry.values())

    def list_by_layer(self, layer: str) -> List[ComponentEntry]:
        return [self._registry[n] for n in self._by_layer.get(layer, [])]

    def _generate_suggestions(self, missing_capability: str, entry: ComponentEntry) -> List[str]:
        """为缺失的依赖生成修复建议"""
        suggestions = []
        
        # 常见缺失能力的建议
        if missing_capability == "cognitive_state_bus":
            suggestions.append("确保 CognitiveStateBus 类使用 @component(provides=['cognitive_state_bus']) 装饰器")
            suggestions.append("检查 cognitive_state_bus.py 是否被正确导入")
        
        elif missing_capability in ["camera/rgb", "camera/rgb_bgr"]:
            suggestions.append(f"'{missing_capability}' 是 pub-sub 数据流，不是组件能力")
            suggestions.append("确保 UnifiedHardwarePool 已启动并推送数据到传感器池")
            suggestions.append("如果需要作为能力，请创建提供此能力的组件")
        
        elif missing_capability in ["audio/raw"]:
            suggestions.append(f"'{missing_capability}' 是 pub-sub 数据流")
            suggestions.append("确保 UnifiedHardwarePool 的音频线程已启动")
        
        elif missing_capability in ["optical_flow", "neuro_vae", "xfm_flow"]:
            suggestions.append(f"组件 '{missing_capability}' 可能未注册或未安装")
            suggestions.append("检查对应模块是否存在且有 @component 装饰器")
        
        else:
            # 通用建议
            suggestions.append(f"查找或创建提供 '{missing_capability}' 能力的组件")
            suggestions.append(f"在组件上添加 @component(provides=['{missing_capability}'])")
        
        # 检查是否有类似名称的组件
        similar_providers = [cap for cap in self._by_provides.keys() 
                           if missing_capability.lower() in cap.lower() or cap.lower() in missing_capability.lower()]
        if similar_providers:
            suggestions.append(f"发现类似能力: {', '.join(similar_providers)}")
        
        return suggestions

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            total = len(self._registry)
            by_layer = {k: len(v) for k, v in self._by_layer.items()}
            all_provides = set()
            all_requires = set()
            for e in self._registry.values():
                all_provides.update(e.provides)
                all_requires.update(e.requires)
            unsatisfied = all_requires - all_provides - {"*"}
            
            # 收集修复建议
            all_suggestions = {}
            for n, e in self._registry.items():
                if e.suggestions:
                    all_suggestions[n] = e.suggestions
            
            return {
                "total_components": total,
                "by_layer": by_layer,
                "capabilities_provided": len(all_provides),
                "capabilities_required": len(all_requires),
                "unsatisfied_capabilities": sorted(unsatisfied),
                "components": {n: {
                    "provides": e.provides, "requires": e.requires,
                    "status": e.status.value, "layer": e.layer,
                    "suggestions": e.suggestions,
                } for n, e in self._registry.items()},
                "suggestions": all_suggestions,
            }

    # ── 自动扫描 ──

    def discover_module(self, module_name: str) -> int:
        try:
            importlib.import_module(module_name)
            return 1
        except Exception as e:
            logger.debug("discover %s: %s", module_name, str(e)[:60])
            return 0

    def discover_package(self, package_path: str, base_package: str) -> int:
        count = 0
        try:
            pkg_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                *package_path.split("."))
            pkg_path = os.path.normpath(pkg_path)
            for _, name, is_pkg in pkgutil.iter_modules([pkg_path]):
                if name.startswith("_"):
                    continue
                mod = base_package + "." + name
                try:
                    importlib.import_module(mod)
                    count += 1
                except Exception as e:
                    _l.debug("CREG-1: %s", e)
        except Exception as e:
            logger.debug("discover_package 操作失败: %s", e)
        return count

    def discover_all(self) -> Dict[str, int]:
        """递归扫描所有层级包并导入模块（触发组件注册）。

        P348-P1A 修复：原实现基准目录为 src/common/L4_0_engines/infra、导入前缀为
        tiandao.*，与真实包结构（根 src/common，包名 common.<层>）不符 → 恒 0 命中。
        """
        scans: Dict[str, int] = {}
        base = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))

        def _scan_recursively(base_path: str, prefix: str) -> int:
            """递归扫描目录并导入模块"""
            count = 0
            for _, name, is_pkg in pkgutil.iter_modules([base_path]):
                if name.startswith("_") or name.startswith("component_"):
                    continue
                mod_path = prefix + "." + name
                try:
                    importlib.import_module(mod_path)
                    count += 1
                    # 如果是包，继续递归扫描
                    if is_pkg:
                        pkg_dir = os.path.join(base_path, name)
                        count += _scan_recursively(pkg_dir, mod_path)
                except Exception as e:
                    logger.debug("_scan_recursively 操作失败: %s", e)
            return count

        layers = [
            "L0_0_adapters", "L1_0_definitions", "L2_0_tools", "L3_0_base",
            "L4_0_engines", "L4_1_models", "L5_0_core", "L5_1_system",
            "L5_2_services"]
        for layer in layers:
            path = os.path.join(base, layer)
            if not os.path.isdir(path):
                continue
            n = _scan_recursively(path, "common." + layer)
            scans[layer] = n

        with self._lock:
            self._registrant_count = len(self._registry)
        scans["_new_registrations"] = self._registrant_count
        logger.info("🔍 discover_all: %s", scans)
        return scans

    # ── 自动接线 ──

    def retry_deferred(self, target: Any = None, max_rounds: int = 3) -> Dict[str, Any]:
        """重试初始化 DEGRADED/FAILED 组件（数据流就绪后调用）"""
        report = {"retried": 0, "new_success": 0, "failed": 0}
        
        for round_idx in range(max_rounds):
            degraded_entries = [e for e in self._registry.values()
                               if e.status in (ComponentStatus.DEGRADED, ComponentStatus.FAILED)]
            if not degraded_entries:
                break
            
            newly_successful = 0
            for entry in degraded_entries:
                entry.status = ComponentStatus.REGISTERED  # 重置状态
                kwargs: Dict[str, Any] = {}
                all_satisfied = True
                
                try:
                    sig = inspect.signature(entry.cls.__init__)
                    param_names = list(sig.parameters.keys())[1:]
                except (ValueError, TypeError):
                    param_names = []
                
                for req in entry.requires:
                    if req == "*":
                        continue
                    providers = self._by_provides.get(req, [])
                    provider_entry = self._registry.get(providers[0]) if providers else None
                    if provider_entry and provider_entry.instance is not None:
                        req_lower = req.lower().replace('_', '')
                        param_name = None
                        best_score = 0
                        for pname in param_names:
                            pname_lower = pname.lower().replace('_', '')
                            if pname_lower == req_lower:
                                param_name = pname
                                break
                            if pname_lower in req_lower or req_lower in pname_lower:
                                score = min(len(pname_lower), len(req_lower))
                                if score > best_score:
                                    best_score = score
                                    param_name = pname
                        if param_name is None:
                            param_name = req
                        kwargs[param_name] = provider_entry.instance
                    else:
                        all_satisfied = False
                        break
                
                if not all_satisfied:
                    entry.status = ComponentStatus.DEGRADED
                    continue
                
                try:
                    instance = entry.cls(**{k: v for k, v in kwargs.items() if v is not None})
                    entry.instance = instance
                    entry.status = ComponentStatus.INSTANTIATED
                    newly_successful += 1
                    if target is not None:
                        attr_name = getattr(entry.cls, '_wire_attr', None)
                        if attr_name is None:
                            attr_name = entry.name.lower() if '_' in entry.name else entry.name.lower()
                        if not hasattr(target, attr_name):
                            setattr(target, attr_name, instance)
                            entry.status = ComponentStatus.WIRED
                except Exception:
                    entry.status = ComponentStatus.FAILED
                    report["failed"] += 1
            
            report["retried"] += len(degraded_entries)
            report["new_success"] += newly_successful
            
            if newly_successful == 0:
                break
        
        if report["new_success"] > 0:
            logger.info("🔄 retry_deferred: 重试 %d 组件, 新增成功 %d",
                       report["retried"], report["new_success"])
        
        return report

    def auto_wire(self, target: Any = None, eager: bool = False) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "total": len(self._registry), "instantiated": 0,
            "wired": 0, "degraded": 0, "failed": 0, "errors": []}

        with self._lock:
            entries = sorted(self._registry.values(),
                             key=lambda e: e.priority)

            for entry in entries:
                if entry.status != ComponentStatus.REGISTERED:
                    continue

                kwargs: Dict[str, Any] = {}
                all_satisfied = True

                # 获取 __init__ 参数签名，以便正确映射 requires → 参数名
                try:
                    sig = inspect.signature(entry.cls.__init__)
                    param_names = list(sig.parameters.keys())[1:]  # 跳过 self
                except (ValueError, TypeError):
                    param_names = []
                
                # 能力名到参数名的映射规则:
                # 1. 直接匹配: "cognitive_state_bus" -> "cognitive_state_bus"
                # 2. 部分匹配: "cognitive_state_bus" -> "bus"
                # 3. 反向匹配: "bus" -> "cognitive_state_bus"
                def _find_matching_param(requirement: str) -> Optional[str]:
                    req_lower = requirement.lower().replace('_', '')
                    best_match = None
                    best_score = 0
                    for pname in param_names:
                        pname_lower = pname.lower().replace('_', '')
                        if pname_lower == req_lower:
                            return pname
                        # 部分匹配
                        if pname_lower in req_lower or req_lower in pname_lower:
                            score = min(len(pname_lower), len(req_lower))
                            if score > best_score:
                                best_score = score
                                best_match = pname
                    return best_match

                for req in entry.requires:
                    if req == "*":
                        continue
                    providers = self._by_provides.get(req, [])
                    if not providers:
                        all_satisfied = False
                        break

                    provider_entry = self._registry.get(providers[0])
                    if provider_entry and provider_entry.instance is not None:
                        # 正确的参数名映射
                        param_name = _find_matching_param(req) or req
                        kwargs[param_name] = provider_entry.instance
                    elif eager:
                        all_satisfied = False
                        break

                if not all_satisfied and not eager:
                    unsatisfied_reqs = [req for req in entry.requires 
                                        if req != "*" and not self._by_provides.get(req)]
                    entry.status = ComponentStatus.DEGRADED
                    entry.error = f"requires {unsatisfied_reqs} unsatisfied"
                    
                    # 生成修复建议
                    suggestions = []
                    for req in unsatisfied_reqs:
                        suggestions.extend(self._generate_suggestions(req, entry))
                    entry.suggestions = suggestions[:3]  # 最多3条建议
                    
                    logger.info("⚠️ %s → DEGRADED: %s", entry.name, entry.error)
                    if suggestions:
                        logger.info("   建议: %s", "; ".join(suggestions[:2]))
                    report["degraded"] += 1
                    continue

                try:
                    instance = entry.cls(**{k: v for k, v in kwargs.items() if v is not None})
                    entry.instance = instance
                    entry.status = ComponentStatus.INSTANTIATED
                    report["instantiated"] += 1

                    if target is not None:
                        attr_name = getattr(entry.cls, '_wire_attr', None)
                        if attr_name is None:
                            attr_name = _camel_to_snake(entry.name)
                        setattr(target, attr_name, instance)
                        entry.status = ComponentStatus.WIRED
                        report["wired"] += 1

                except Exception as e:
                    entry.status = ComponentStatus.FAILED
                    entry.error = str(e)[:120]
                    logger.info("❌ %s → FAILED: %s", entry.name, str(e)[:80])
                    report["failed"] += 1
                    report["errors"].append({"component": entry.name, "error": str(e)[:120]})

        logger.info("🔧 auto_wire: %d instantiated, %d wired, %d degraded, %d failed",
                    report["instantiated"], report["wired"],
                    report["degraded"], report["failed"])
        return report

    @property
    def booted(self) -> bool:
        return self._booted


# ═══════════════════════════════════════════════════════════
# @component 装饰器
# ═══════════════════════════════════════════════════════════

def component(
    provides: Union[str, List[str]] = None,
    requires: Union[str, List[str]] = None,
    name: str = None,
    priority: int = 100,
    layer: str = "core",
    wire_attr: str = None,
):
    """类装饰器 — 类在import时自动注册到ComponentRegistry

    @component(provides=["object_detection"], requires=["camera/rgb"])
    class YoloDetector:
        ...

    这等同于手动注册:
      ComponentRegistry.get_instance().register(YoloDetector, provides=[...], requires=[...])

    参数:
      provides: 能力列表 (str或List[str]), 其他组件的requires可以匹配
      requires: 依赖的能力列表, auto_wire时自动查找provides匹配者注入
      name: 注册名, 默认类名
      priority: 优先级, 越小越先实例化
      layer: 分层 (core/models/pipelines/services)
      wire_attr: 注入到target时的属性名, 默认camel_to_snake
    """
    if provides is None:
        provides = []
    elif isinstance(provides, str):
        provides = [provides]
    if requires is None:
        requires = []
    elif isinstance(requires, str):
        requires = [requires]

    def decorator(cls):
        cls._component_provides = provides
        cls._component_requires = requires
        cls._component_name = name or cls.__name__
        cls._component_priority = priority
        cls._component_layer = layer
        if wire_attr:
            cls._wire_attr = wire_attr

        try:
            ComponentRegistry.get_instance().register(
                cls,
                name=cls._component_name,
                provides=provides,
                requires=requires,
                priority=priority,
                layer=layer,
                module_path=cls.__module__ + "." + cls.__qualname__,
            )
        except Exception as e:
            _l.debug("CREG-4: %s", e)

        return cls

    return decorator


# ═══════════════════════════════════════════════════════════
# 自动接线引导器 — 在 TiandaoSystem._boot() 中调用
# ═══════════════════════════════════════════════════════════

class AutoWireBootstrapper(BaseModule):
    """系统启动时自动接线所有已注册组件"""

    @staticmethod
    def discover_and_wire(target: Any, logger_obj=None) -> Dict[str, Any]:
        lg = logger_obj or logging.getLogger("AutoWire")
        registry = ComponentRegistry.get_instance()

        lg.info("[自动接线] 扫描并注册所有组件...")
        scan_result = registry.discover_all()
        mod_count = sum(v for k, v in scan_result.items() if k != "_new_registrations")

        lg.info("[自动接线] 发现 %d 模块, 已注册 %d 组件",
                mod_count, len(registry._registry))

        wire_report = registry.auto_wire(target=target, eager=False)

        summary = registry.summary()
        unsatisfied = summary.get("unsatisfied_capabilities", [])
        if unsatisfied:
            lg.info("[自动接线] ⚠️ 未满足能力: %s", unsatisfied)

        lg.info("[自动接线] ✅ %d实例化 %d注入 %d降级 %d失败",
                wire_report["instantiated"], wire_report["wired"],
                wire_report["degraded"], wire_report["failed"])

        return {**wire_report, "scan": scan_result, "summary": summary}


def _camel_to_snake(name: str) -> str:
    result = []
    for i, c in enumerate(name):
        if c.isupper() and i > 0 and name[i - 1].islower():
            result.append("_")
        result.append(c.lower())
    return "".join(result)


# ═══════════════════════════════════════════════════════════
# 模块自动加载 — import tian_interfacedao.core.component_registry 时自动注册 scan_path
# ═══════════════════════════════════════════════════════════

_CORE_SCAN_PATHS = [
    "common.L5_0_core",
    "tiandao.pipelines",
    "common.L4_1_models.neuro",
]

# 顶层便利函数
def discover_all_components(logger_obj=None) -> Dict[str, Any]:
    return AutoWireBootstrapper.discover_and_wire(
        target=None, logger_obj=logger_obj)

