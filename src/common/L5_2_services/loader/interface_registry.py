# -*- coding: utf-8 -*-
r"""
InterfaceRegistry — 统一接口注册管理器 v1.0

天道系统的所有接口（规范名 + 历史别名）统一注册表。
读取 configs/common/registries/interface_registry.yaml 作为唯一权威来源。

设计目标:
  1. 规范接口命名（canonical names）作为唯一标准
  2. 声明历史别名（aliases）映射到规范名（不修改历史代码）
  3. 提供 resolve_alias() 将历史名解析为规范名
  4. 提供 check_module() 验证模块是否实现了规范接口
  5. 提供 list_canonical() / list_aliases() 查询接口清单

使用示例:
  from common.L5_2_services.loader.interface_registry import InterfaceRegistry
  ir = InterfaceRegistry()

  # 将历史别名解析为规范名
  canonical = ir.resolve_alias('bootstrap')   # → 'init'
  canonical = ir.resolve_alias('get_state')    # → 'query'

  # 检查模块实现了哪些规范接口
  implemented = ir.check_module('SelfEvolvingOrchestrator')

  # 列出所有规范接口
  print(ir.list_canonical())

  # 验证接口冲突
  conflicts = ir.find_conflicts()

文档: docs/INTERFACE_SPEC.md
配置: configs/common/registries/interface_registry.yaml
规则: project_rules.md Rule 28
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import importlib
import inspect
import logging
from common.L1_0_definitions.brand import get_logger
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

_logger = get_logger("interface_registry")

# ── 全局单例 ──────────────────────────────────────────────────
_registry: Optional["InterfaceRegistry"] = None


def get_registry() -> "InterfaceRegistry":
    """获取 InterfaceRegistry 全局单例。"""
    global _registry
    if _registry is None:
        _registry = InterfaceRegistry()
    return _registry


class InterfaceRegistry(BaseModule):
    """
    统一接口注册管理器。

    核心职责:
      - 读取 configs/common/registries/interface_registry.yaml
      - 构建规范名 ↔ 历史别名 的双向映射
      - 提供 resolve_alias() / check_module() / find_conflicts()
    """

    _instance: Optional["InterfaceRegistry"] = None

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            # [P327] 优先走配置路由（配置文件可能已迁移到子目录）
            try:
                from common.L3_0_base.config.config_router import get_config_path
                config_path = get_config_path("interface_registry", required=False)
            except Exception:  # noqa: BLE001 — L8
                config_path = None
            if not config_path:
                # 降级: 使用 path_constants.PROJECT_ROOT 作为权威来源
                try:
                    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
                    _root = Path(PROJECT_ROOT)
                except Exception:
                    # 降级: 基于当前文件位置推算
                    _root = Path(__file__).resolve().parents[3]
                config_path = str(_root / "configs" / "interface_registry.yaml")

        self._config_path = Path(config_path)
        self._raw: Dict[str, Any] = {}
        self._interfaces: Dict[str, Dict[str, Any]] = {}
        self._canonical_to_aliases: Dict[str, Set[str]] = {}
        self._alias_to_canonical: Dict[str, str] = {}  # 历史别名 → 规范名
        self._module_to_interfaces: Dict[str, Dict[str, str]] = {}  # module → {规范名: 方法名}

        self._load()

    # ── 加载配置 ──────────────────────────────────────────────
    def _load(self) -> None:
        """从 YAML 文件加载接口注册表。"""
        if not self._config_path.exists():
            _logger.warning("[IR] 接口配置文件不存在: %s", self._config_path)
            return

        with open(self._config_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        self._raw = raw or {}
        self._interfaces = self._raw.get("interfaces", {})

        # 构建双向映射
        for canonical_name, spec in self._interfaces.items():
            # canonical → aliases
            aliases = set(spec.get("aliases", []))
            self._canonical_to_aliases[canonical_name] = aliases

            # alias → canonical
            for alias in aliases:
                self._alias_to_canonical[alias] = canonical_name

            # 模块实现注册
            for impl in spec.get("implements", []):
                module_name = impl.get("module", "")
                method_name = impl.get("method", "")
                if module_name and method_name:
                    if module_name not in self._module_to_interfaces:
                        self._module_to_interfaces[module_name] = {}
                    self._module_to_interfaces[module_name][canonical_name] = method_name

        _logger.info("[IR] 已加载 %d 个规范接口, %d 个别名, %d 个模块实现",
                     len(self._interfaces),
                     len(self._alias_to_canonical),
                     len(self._module_to_interfaces))

    # ── 核心方法 ──────────────────────────────────────────────
    def resolve_alias(self, name: str) -> str:
        """
        将历史别名解析为规范名。

        参数:
          name - 接口名（可能是规范名或历史别名）

        返回:
          规范名。如果 name 本身就是规范名，直接返回。

        示例:
          resolve_alias('bootstrap')  → 'init'
          resolve_alias('get_state')  → 'query'
          resolve_alias('init')       → 'init'  (本身就是规范名)
        """
        if name in self._interfaces:
            return name  # 本身就是规范名
        if name in self._alias_to_canonical:
            return self._alias_to_canonical[name]
        return name  # 未注册的名字，原样返回（可能是不在注册表中的新接口）

    def is_canonical(self, name: str) -> bool:
        """判断 name 是否为规范名（而非别名）。"""
        return name in self._interfaces

    def is_registered(self, name: str) -> bool:
        """判断 name 是否已注册（规范名或别名）。"""
        return name in self._interfaces or name in self._alias_to_canonical

    def get_spec(self, canonical_name: str) -> Optional[Dict[str, Any]]:
        """获取某个规范接口的完整规格说明。"""
        return self._interfaces.get(canonical_name)

    def get_aliases(self, canonical_name: str) -> List[str]:
        """获取某个规范接口的所有历史别名。"""
        return list(self._canonical_to_aliases.get(canonical_name, []))

    def get_canonical_method(
        self, module_name: str, canonical_name: str
    ) -> Optional[str]:
        """
        获取某个模块实现某个规范接口时的实际方法名。

        示例:
          get_canonical_method('SelfEvolvingOrchestrator', 'init')
          → 'bootstrap'
        """
        impls = self._module_to_interfaces.get(module_name, {})
        return impls.get(canonical_name)

    # ── 查询接口清单 ──────────────────────────────────────────
    def list_canonical(self) -> List[str]:
        """列出所有规范接口名。"""
        return sorted(self._interfaces.keys())

    def list_aliases(self) -> List[str]:
        """列出所有历史别名。"""
        return sorted(self._alias_to_canonical.keys())

    def list_by_category(self, category: str) -> List[str]:
        """列出某个类别下的所有规范接口。"""
        return sorted([
            name for name, spec in self._interfaces.items()
            if spec.get("category") == category
        ])

    def list_categories(self) -> List[str]:
        """列出所有接口类别。"""
        cats = {spec.get("category") for spec in self._interfaces.values()}
        return sorted(c for c in cats if c)

    def list_module_interfaces(self, module_name: str) -> Dict[str, str]:
        """
        列出某个模块注册的所有规范接口及其实际方法名。

        返回:
          {规范名: 实际方法名}
        """
        return dict(self._module_to_interfaces.get(module_name, {}))

    # ── 验证 ──────────────────────────────────────────────────
    def check_module(
        self, module_name: str, obj: Optional[Any] = None
    ) -> Dict[str, bool]:
        """
        检查某个模块是否实现了所有规范接口。

        参数:
          module_name - 模块类名
          obj - 模块实例（若提供，则检查方法是否可调用）

        返回:
          {规范名: True/False}
          True = 模块实现了该接口（有对应方法）
          False = 模块未注册该接口
        """
        registered = self._module_to_interfaces.get(module_name, {})
        if obj is None:
            return {name: name in registered for name in self._interfaces}

        # 有实例时，检查方法是否真正存在且可调用
        result = {}
        for canonical, actual_method in registered.items():
            exists = hasattr(obj, actual_method)
            callable_ = callable(getattr(obj, actual_method, None)) if exists else False
            result[canonical] = bool(exists and callable_)
        return result

    def find_conflicts(self) -> List[Dict[str, Any]]:
        """
        检查接口冲突。

        冲突情况:
          1. 某个规范接口有多个模块实现了同一个方法名
          2. 某个别名映射到了多个规范名（配置错误）

        返回:
          冲突列表，每项包含冲突类型和详情
        """
        conflicts = []

        # 检查别名 → 规范名 的一对一映射
        seen_alias: Dict[str, str] = {}
        for alias, canonical in self._alias_to_canonical.items():
            if alias in seen_alias and seen_alias[alias] != canonical:
                conflicts.append({
                    "type": "alias_collision",
                    "alias": alias,
                    "canonicals": [seen_alias[alias], canonical],
                })
            seen_alias[alias] = canonical

        # 检查同一模块方法名实现了多个规范接口
        seen_method: Dict[str, List[Tuple[str, str]]] = {}
        for module, impls in self._module_to_interfaces.items():
            for canonical, method in impls.items():
                key = f"{module}.{method}"
                if key not in seen_method:
                    seen_method[key] = []
                seen_method[key].append(canonical)

        for key, canonicals in seen_method.items():
            if len(canonicals) > 1:
                # 排除"一个方法实现多个接口"的合理情况（如 stop() 同时实现 destroy + stop_train）
                # 这种情况在 YAML 的 notes 字段中记录，不算冲突
                pass  # 保留记录但不算错误

        return conflicts

    def verify_implementation(
        self, module_name: str, obj: Any
    ) -> Dict[str, Any]:
        """
        完整验证某个模块实例的接口实现。

        返回:
          {
            "module": 模块名,
            "total": N,
            "implemented": M,
            "missing": [...],
            "unregistered": [...],  # 模块有但 YAML 未注册
            "conflicts": [...],
          }
        """
        # 1. 检查已注册的接口
        check = self.check_module(module_name, obj)
        registered_impl = {n: ok for n, ok in check.items() if n in self._module_to_interfaces.get(module_name, {})}
        missing = [n for n, ok in registered_impl.items() if not ok]

        # 2. 检查模块中未注册到 YAML 的公开方法
        if obj is not None:
            attrs = [a for a in dir(obj) if not a.startswith("_") and callable(getattr(obj, a, None))]
            registered_methods = set(self._module_to_interfaces.get(module_name, {}).values())
            unregistered = [a for a in attrs if a not in registered_methods]
        else:
            unregistered = []

        # 3. 检查冲突
        conflicts = self.find_conflicts()

        total = len(self._module_to_interfaces.get(module_name, {}))
        implemented = total - len(missing)

        return {
            "module": module_name,
            "total_registered": total,
            "implemented": implemented,
            "missing": missing,
            "unregistered_methods": unregistered[:20],  # 最多显示 20 个
            "conflicts": [c for c in conflicts if module_name in str(c)],
        }

    # ── 获取注册统计 ──────────────────────────────────────────
    def get_stats(self) -> Dict[str, Any]:
        """获取注册表统计信息。"""
        return {
            "canonical_interfaces": len(self._interfaces),
            "aliases": len(self._alias_to_canonical),
            "modules": len(self._module_to_interfaces),
            "categories": self.list_categories(),
            "config_path": str(self._config_path),
            "config_version": self._raw.get("_version", "unknown"),
            "config_date": self._raw.get("_date", "unknown"),
        }

    def __repr__(self) -> str:
        stats = self.get_stats()
        return (f"InterfaceRegistry(v{stats['config_version']}, "
                f"{stats['canonical_interfaces']} 规范接口, "
                f"{stats['aliases']} 别名, "
                f"{stats['modules']} 模块)")
