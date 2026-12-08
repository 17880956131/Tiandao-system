# -*- coding: utf-8 -*-
"""CoreVersioning — 核心架构版本化 + 插件适配层

核心思想:
  核心架构也会演化 (v1→v2→v3)，但旧插件不应被丢弃。
  通过"接口版本化 + 插件适配器"，让旧插件在核心升级后继续可用。

三层设计:
  1. CoreVersion     — 语义化版本号 (major.minor.patch)
  2. IPluginAdapter  — 适配器接口：将 v1 插件包装为 v2 核心可用
  3. AdapterRegistry — 自动选择适配器链

插件声明:
  class MyPlugin(AlgorithmPlugin):
      plugin_id = "vision.my"
      compatible_core_versions = ["2.0", "2.1"]  # 声明的支持范围

适配器注册:
  @register_adapter("v1", "v2")
  class MyAdapterV1ToV2(IPluginAdapter): ...

加载时:
  PluginManager 自动检测版本不匹配 → 查找适配器链 → 包装插件
  v1 插件 → Adapter(v1→v2) → Adapter(v2→v3) → 当前核心 v3

权重迁移:
  与 core_weight_store.migrate_core_weights() 协同工作:
    - 核心升级时: 旧权重 → param_map → 新核心权重
    - 蒸馏模式: 旧核心(教师) → 蒸馏 → 新核心(学生)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type
from common.L1_0_definitions.strict_init import handle_init_error

from common.L1_0_definitions.constants.path_constants import CONFIG_DIR

logger = logging.getLogger("CoreVersioning")

# =============================================================================
# CoreVersion — 语义化版本号
# =============================================================================

@dataclass(frozen=True)
class CoreVersion(BaseModule):
    major: int
    minor: int = 0
    patch: int = 0

    def __str__(self) -> str:
        return "%d.%d.%d" % (self.major, self.minor, self.patch)

    def __repr__(self) -> str:
        return "CoreVersion(%s)" % self

    @classmethod
    def parse(cls, ver_str: str) -> "CoreVersion":
        """解析 '2.1.0', '2.1', 'v2.1' 等格式"""
        s = ver_str.strip().lstrip("vV")
        parts = s.split(".")
        major = int(parts[0]) if len(parts) > 0 else 0
        minor = int(parts[1]) if len(parts) > 1 else 0
        patch = int(parts[2]) if len(parts) > 2 else 0
        return cls(major, minor, patch)

    @classmethod
    def from_config(cls, project_root: str = ".") -> Optional["CoreVersion"]:
        """从 configs/core_version.yaml 或 module_integration.yaml 提取"""

        cv_path = CONFIG_DIR / "core_version.yaml"
        if cv_path.exists():
            try:
                import yaml
                with open(cv_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
                ver_str = cfg.get("version", cfg.get("core_version", ""))
                if ver_str:
                    return cls.parse(str(ver_str))
            except Exception as e:  # noqa: BLE001
                handle_init_error("core_versioning", e, logger=logger)
                logger.debug("from_config 执行失败: %s", e)
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        mi_path = CONFIG_DIR / "module_integration.yaml"
        # P327: 路由优先，路由不可用则保留原路径（降级）
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("module_integration", required=False)
            if _routed:
                mi_path = Path(_routed)
        except Exception as e:  # noqa: BLE001
            handle_init_error("core_versioning", e, logger=logger)
            logger.warning("from_config 执行失败: %s", e)
        if mi_path.exists():
            try:
                import yaml
                with open(mi_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
                ver_str = cfg.get("version", cfg.get("core_version", ""))
                if ver_str:
                    return cls.parse(str(ver_str))
            except Exception as e:  # noqa: BLE001
                handle_init_error("core_versioning", e, logger=logger)
                logger.debug("from_config 执行失败: %s", e)
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return None

    def is_compatible_with(self, other: "CoreVersion") -> bool:
        """判断两个版本是否兼容 (同主版本号即兼容)"""
        return self.major == other.major

    def bump_type(self, prev: "CoreVersion") -> str:
        if self.major != prev.major:
            return "major"
        if self.minor != prev.minor:
            return "minor"
        return "patch"


# =============================================================================
# IPluginAdapter — 插件适配器接口
# =============================================================================

class IPluginAdapter(ABC, BaseModule):
    """插件适配器基类

    将"为旧核心编写的插件"转换为"新核心可调用"。

    子类需实现:
      adapter_from: Tuple[CoreVersion, CoreVersion]  ← 支持的转换方向
      adapt()      → 转换调用

    注册方式:
      AdapterRegistry.register(MyAdapter)
      或装饰器: @register_adapter("v1", "v2")
    """

    adapter_from: Tuple[CoreVersion, CoreVersion] = (
        CoreVersion(1, 0, 0), CoreVersion(2, 0, 0))

    def __init__(self, plugin: Any):
        self._plugin = plugin

    @property
    def plugin(self) -> Any:
        return self._plugin

    @abstractmethod
    def adapt_execute(self, method_name: str,
                       *args, **kwargs) -> Any:
        """适配 execute() 调用"""
        pass

    def adapt_input(self, input_data: dict) -> dict:
        """子类可重写: 转换输入格式"""
        return input_data

    def adapt_output(self, output_data: dict) -> dict:
        """子类可重写: 转换输出格式"""
        return output_data

    def __getattr__(self, name: str):
        try:
            return object.__getattribute__(self, name)
        except AttributeError as e:
            logger.warning("__getattr__ 执行失败: %s", e)
            return getattr(self._plugin, name)

    def on_perceive(self, perception, ctx):
        return self.adapt_execute("on_perceive", perception, ctx)

    def on_verify_input(self, report, perception, ctx):
        return self.adapt_execute("on_verify_input", report, perception, ctx)

    def on_verify_output(self, report, action, ctx):
        return self.adapt_execute("on_verify_output", report, action, ctx)

    def on_learn(self, output_vr, cognitive, action, ctx):
        return self.adapt_execute("on_learn", output_vr, cognitive, action, ctx)

    def on_post_action(self, result, ctx):
        return self.adapt_execute("on_post_action", result, ctx)

    def execute(self, input_data: dict, context) -> dict:
        adapted = self.adapt_input(input_data)
        output = self._plugin.execute(adapted, context)
        return self.adapt_output(output)

    def health_check(self) -> bool:
        return self._plugin.health_check()

    def initialize(self, config: dict = None) -> bool:
        return self._plugin.initialize(config)


# =============================================================================
# AdapterRegistry — 适配器注册与自动选择
# =============================================================================

class L4VersioningAdapterRegistry(BaseModule):
    _adapters: Dict[Tuple[CoreVersion, CoreVersion],
                     Type[IPluginAdapter]] = {}

    @classmethod
    def register(cls, adapter_cls: Type[IPluginAdapter]):
        key = adapter_cls.adapter_from
        cls._adapters[key] = adapter_cls
        logger.debug("适配器注册: %s → %s",
                      key[0], key[1])

    @classmethod
    def resolve(
        cls,
        plugin_version: CoreVersion,
        current_core: CoreVersion,
    ) -> Optional[Type[IPluginAdapter]]:
        """查找适配器链: plugin_ver → ... → current_core"""
        if plugin_version.is_compatible_with(current_core):
            return None

        # 阶段1: 精确匹配
        key = (plugin_version, current_core)
        if key in cls._adapters:
            return cls._adapters[key]

        # 阶段2: 宽松匹配 (同主版本 → 更高主版本)
        for (fr, to), adapter in cls._adapters.items():
            if fr.major == plugin_version.major and to.is_compatible_with(
                    current_core):
                return adapter

        return None

    @classmethod
    def list_adapters(cls) -> List[Dict[str, str]]:
        result = []
        for (fr, to), adapter_cls in cls._adapters.items():
            result.append({
                "from": str(fr),
                "to": str(to),
                "adapter": adapter_cls.__name__,
            })
        return result


# =============================================================================
# 装饰器: @register_adapter
# =============================================================================

def register_adapter(from_ver: str, to_ver: str):
    """将适配器注册到 AdapterRegistry

    @register_adapter("1.0", "2.0")
    class MyAdapter(IPluginAdapter):
        adapter_from = (CoreVersion.parse("1.0"), CoreVersion.parse("2.0"))
        ...
    """
    fr = CoreVersion.parse(from_ver)
    to = CoreVersion.parse(to_ver)

    def decorator(cls):
        cls.adapter_from = (fr, to)
        L4VersioningAdapterRegistry.register(cls)  # [修复 2026-08-17 代码内部死引用专项] AdapterRegistry → L4VersioningAdapterRegistry
        return cls
    return decorator


# =============================================================================
# PluginManager 集成: 加载时自动适配
# =============================================================================

def wrap_plugin_with_adapters(
    plugin: Any,
    plugin_declared_versions: List[str],
    current_core: CoreVersion,
) -> Any:
    """PluginManager 加载插件时调用此函数

    如果插件的 compatible_core_versions 不匹配当前核心，
    自动查找适配器并包装。
    """
    if not plugin_declared_versions:
        return plugin

    declared = [CoreVersion.parse(v) for v in plugin_declared_versions]
    matching = [v for v in declared if v.is_compatible_with(current_core)]

    if matching:
        return plugin

    # 不兼容 → 找适配器
    best_match = min(declared, key=lambda v: abs(v.major - current_core.major))

    adapter_cls = AdapterRegistry.resolve(best_match, current_core)
    if adapter_cls is not None:
        logger.info(
            "插件 %s (v%s) 不兼容核心 v%s → 使用适配器 %s",
            getattr(plugin, "plugin_id", "?"),
            best_match, current_core, adapter_cls.__name__)
        return adapter_cls(plugin)

    logger.warning(
        "插件 %s: 核心版本 %s 不在声明范围 %s 且无适配器 — 跳过",
        getattr(plugin, "plugin_id", "?"),
        current_core, plugin_declared_versions)
    return None


# =============================================================================
# 示例适配器 (骨架) — 实际使用时继承并实现
# =============================================================================

@register_adapter("1.0", "2.0")
class ExampleV1ToV2Adapter(IPluginAdapter):
    """示例: v1 插件 → v2 核心适配器

    实际使用时继承此类并重写 adapt_xxx 方法
    """

    def adapt_execute(self, method_name: str, *args, **kwargs) -> Any:
        method = getattr(self._plugin, method_name, None)
        if method is None:
            return None
        return method(*args, **kwargs)

    def adapt_input(self, input_data: dict) -> dict:
        return input_data

    def adapt_output(self, output_data: dict) -> dict:
        return output_data


__all__ = [
    "CoreVersion",
    "IPluginAdapter",
    "L4VersioningAdapterRegistry",  # [修复 2026-08-17 代码内部死引用专项] AdapterRegistry → L4VersioningAdapterRegistry
    "register_adapter",
    "wrap_plugin_with_adapters",
    "ExampleV1ToV2Adapter",
]
