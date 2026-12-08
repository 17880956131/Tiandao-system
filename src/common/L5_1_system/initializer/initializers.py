# -*- coding: utf-8 -*-
"""
天道系统初始化器模块
负责各子系统的初始化。

v3.2: 完全配置驱动 — 新增模块只需修改YAML配置，无需改代码
      移除所有硬编码的 init_xxx() 静态方法
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

from typing import Any, Dict, List, Optional, Callable
from common.L1_0_definitions.constants.path_constants import config_get as configuration_get
from .config_loader import ConfigLoader
from .discovery import ModuleDiscovery
from .resolver import DependencyResolver
from .instance_factory import InstanceFactory
from .lifecycle_manager import LifecycleManager
from .error_handler import ErrorHandler


import logging
_logger = logging.getLogger(__name__)
class SystemInitializers(BaseModule):
    """系统初始化器 — 完全配置驱动架构"""

    def __init__(self, logger):
        self.logger = logger
        self.config_loader = ConfigLoader()
        self.module_discovery = ModuleDiscovery(logger)
        self.dependency_resolver = DependencyResolver(logger)
        self.instance_factory = InstanceFactory(logger)
        self.lifecycle_manager = LifecycleManager(logger)
        self.error_handler = ErrorHandler(logger)

    def init_all_from_config(self, components: Dict[str, Any],
                            skip_keys: Optional[set] = None) -> Dict[str, Any]:
        """从配置文件初始化所有模块（完全配置驱动）"""
        skip = skip_keys or set()

        try:
            module_configs = self.config_loader.get_module_configs()
            init_order = self.config_loader.get_init_order()
        except Exception as e:
            self.logger.error("❌ 无法加载集成配置: %s", e)
            return components

        if not init_order:
            self.logger.warning("⚠️ init_order 为空，无法初始化模块")
            return components

        self.logger.info("[初始化] 开始配置驱动初始化 (%d 个模块)", len(init_order))

        # 构建依赖图并检查循环依赖
        self.dependency_resolver.build_dependency_graph(module_configs)
        cycle = self.dependency_resolver.check_circular_dependency()
        if cycle:
            self.logger.error("❌ 检测到循环依赖: %s", " → ".join(cycle))
            return components

        loaded, deferred = 0, 0
        deferred_refs = []

        for module_key in init_order:
            if module_key in skip:
                continue

            info = module_configs.get(module_key, {})
            if not info.get("enabled", True):
                continue

            try:
                self._init_single_module(module_key, info, components, deferred_refs)
                loaded += 1
            except Exception as e:
                self.error_handler.handle_error(e, module_key)

        for entry in deferred_refs:
            self._resolve_refs_and_bind(entry, components)
            deferred += 1

        self.logger.info("[初始化] ✅ 配置驱动加载完成: %d/%d 个模块 (含 %d 个依赖注入)",
                         loaded, len(init_order), deferred)
        return components

    def _init_single_module(self, module_key: str, info: Dict[str, Any],
                           components: Dict[str, Any], deferred_refs: List):
        """初始化单个模块（完全配置驱动）"""
        python_path = info.get("python_path", "")
        exports = info.get("exports", [])
        init_method = info.get("init_method", "")  # 配置驱动的初始化方法
        init_args = info.get("init_args", {})
        post_init_method = info.get("post_init", "")

        module_info = self.module_discovery.discover_module_info(module_key, info)

        if self.dependency_resolver.has_references(init_args):
            instance = self.instance_factory.create_instance(module_info, {})
            if instance is not None:
                components[module_key] = instance
                self.lifecycle_manager.register_instance(module_key, instance)
                deferred_refs.append({
                    "key": module_key,
                    "init_args": init_args,
                    "post_init": post_init_method,
                    "module_info": module_info,
                })
        else:
            instance = self.instance_factory.create_instance(module_info, init_args)
            if instance is not None:
                components[module_key] = instance
                self.lifecycle_manager.register_instance(module_key, instance)
                if post_init_method:
                    self.lifecycle_manager.call_post_init(instance, post_init_method)
            else:
                components[module_key] = module_info.module

    def _resolve_refs_and_bind(self, entry: Dict[str, Any], components: Dict[str, Any]):
        """解析引用并绑定依赖"""
        module_key = entry["key"]
        init_args = entry["init_args"]
        post_init_method = entry["post_init"]

        instance = components.get(module_key)
        if instance is None:
            return

        resolved_args = self.dependency_resolver.resolve_references(init_args, components)

        try:
            setattr(instance, "_injected_args", resolved_args)
            types_info = {
                k: type(v).__name__
                for k, v in resolved_args.items() if v is not None
            }
            self.logger.debug("  [注入] %s ← %s", module_key, types_info)
        except Exception as e:
            _logger.debug("_resolve_refs_and_bind 操作失败: %s", e)

        if post_init_method and resolved_args:
            self.lifecycle_manager.call_post_init(instance, post_init_method, resolved_args)

    def init_from_mount_config(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """从 _system_mount.yaml 初始化核心组件（支持多轮迭代+详细日志）"""
        self.logger.info("[挂载] ─────────────────────────────────")
        self.logger.info("[挂载] 从系统挂载配置初始化")
        self.logger.info("[挂载] ─────────────────────────────────")
        
        try:
            mount_config = self.config_loader.get_mount_config()
        except Exception as e:
            self.logger.warning("[挂载] 无法加载挂载配置: %s", e)
            return components

        # 多轮迭代：直到没有新组件被初始化
        max_iterations = 5
        iteration = 0
        skipped_by_deps: Dict[str, List[str]] = {}
        
        while iteration < max_iterations:
            iteration += 1
            newly_initialized = 0
            round_skipped = 0
            round_failed = 0
            
            for phase in mount_config:
                phase_name = phase.get("name", "unknown")
                phase_steps = phase.get("steps", [])
                
                for step in phase_steps:
                    method_name = step.get("method", "")
                    attr_name = step.get("attr", "")
                    depends_on = step.get("depends_on", [])
                    
                    # 跳过已初始化的组件
                    if attr_name and attr_name in components:
                        continue
                    
                    # 检查依赖是否已满足
                    if depends_on and not all(dep in components for dep in depends_on):
                        missing = [d for d in depends_on if d not in components]
                        skipped_by_deps[attr_name or method_name] = missing
                        round_skipped += 1
                        continue
                    
                    try:
                        instance = self._init_from_step(method_name, step)
                        if instance is not None:
                            if attr_name:
                                components[attr_name] = instance
                            elif method_name:
                                components[method_name] = instance
                            newly_initialized += 1
                            deps_info = f" (依赖: {depends_on})" if depends_on else ""
                            self.logger.info("    ✅ %s → %s 已初始化%s",
                                           phase_name, attr_name or method_name, deps_info)
                    except Exception as e:
                        round_failed += 1
                        self.logger.info("    ❌ %s: %s", attr_name or method_name, str(e)[:60])
            
            self.logger.info("[挂载] 第 %d 轮: 新增 %d, 跳过 %d(依赖), 失败 %d",
                           iteration, newly_initialized, round_skipped, round_failed)
            
            if newly_initialized == 0:
                break
        
        # 汇总结果
        total = sum(len(phase.get("steps", [])) for phase in mount_config)
        self.logger.info("[挂载] ─────────────────────────────────")
        self.logger.info("[挂载] 配置驱动初始化完成: %d/%d 个组件", len(components), total)
        
        if skipped_by_deps:
            self.logger.info("[挂载] 因依赖未就绪的组件:")
            for name, missing in list(skipped_by_deps.items())[:5]:
                self.logger.info("    · %s → 需要: %s", name, missing)
        
        return components

    def _init_from_step(self, method_name: str, step: Dict[str, Any]) -> Any:
        """从配置步骤初始化模块（反射调用）"""
        python_path = step.get("python_path")
        init_method = step.get("init_method", "")
        init_args = step.get("init_args", {})

        if python_path and init_method:
            try:
                module = __import__(python_path, fromlist=[""])
                factory_func = getattr(module, init_method, None)
                if factory_func and callable(factory_func):
                    return factory_func(**init_args)
            except Exception as e:
                self.logger.debug("    反射调用失败 %s.%s: %s", python_path, init_method, e)

        return None

    @staticmethod
    def discover_modules(logger) -> Dict[str, Any]:
        """自动模块发现（保留为兼容接口）"""
        logger.info("[发现] 自动模块发现")
        try:
            from common.L5_2_services.loader.interface_registry import get_registry
            registry = get_registry()
            all_modules = registry.list_canonical()
            logger.info("   发现 %s 个模块", len(all_modules))
            return {'module_registry': registry, 'all': all_modules}
        except Exception as e:
            logger.warning("⚠️ 自动模块发现失败: %s", e)
            return {}

    @staticmethod
    def run_integration_validation(logger):
        """集成验证（保留为兼容接口）"""
        logger.info("[验证] 集成验证")
        try:
            import subprocess
            import sys
            result = subprocess.run(
                [sys.executable, "scripts/verify_integration.py"],
                capture_output=True, text=True, timeout=60, cwd=".",
            )
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    if "验证结果" in line or "通过" in line:
                        logger.info("   %s", line.strip())
        except Exception as e:
            _logger.debug("run_integration_validation 操作失败: %s", e)
