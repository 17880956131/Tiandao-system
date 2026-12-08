# -*- coding: utf-8 -*-
"""工具模块 - 提供通用工具函数"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .code_analyzer import CodeAnalyzer
    from .config_validator import ConfigSecurityError
    from .data_paths import DataPathManager
    from .encoding_manager import EncodingManager
    from .error_isolation import ErrorIsolationDecorator
    from .extractor import Extractor
    from .hot_reload import HotReloadManager
    from .path.scanner import PathScanner
    from .performance_optimizer import PerformanceOptimizer
    from .pretrained_lifecycle import (
        ModelStatus, LifecycleEntry, ManifestManager,
        PretrainedCleaner, PretrainedLifecycleManager)
    from .resource_loader import ResourceLoader
    from .sanitizer import Sanitizer
    from .snapshot_exporter import (
        SnapshotFormat, Provenance, SnapshotReport, SnapshotExporter)

# Adapter / Validator / ProductionManager 已合并至 sanitize_pipeline.py
# 如需使用，请 from common.L5_2_services.trunk.pipeline import Adapter, Validator, ProductionManager

__all__ = [
    "CodeAnalyzer", "ConfigSecurityError",
    "DataPathManager", "EncodingManager", "Extractor",
    "HotReloadManager", "PerformanceOptimizer", "ResourceLoader",
    "Sanitizer",
    "ModelStatus", "LifecycleEntry", "ManifestManager",
    "PretrainedCleaner", "PretrainedLifecycleManager",
    "SnapshotFormat", "Provenance", "SnapshotReport", "SnapshotExporter",
    "ModuleHotReloader", "module_hot_reloader",
    "hot_reload_decorator", "reload_module",
    "start_hot_reloader", "stop_hot_reloader",
]


def __getattr__(name):
    if name in __all__:
        import importlib
        module_map = {
            'CodeAnalyzer': 'code_analyzer',
            'ConfigSecurityError': 'config_validator',
            'DataPathManager': 'data_paths',
            'EncodingManager': 'encoding_manager',
            'Extractor': 'extractor',
            'HotReloadManager': 'hot_reload',
            'PerformanceOptimizer': 'performance_optimizer',
            'ResourceLoader': 'resource_loader',
            'Sanitizer': 'sanitizer',
            'ModelStatus': 'pretrained_lifecycle',
            'LifecycleEntry': 'pretrained_lifecycle',
            'ManifestManager': 'pretrained_lifecycle',
            'PretrainedCleaner': 'pretrained_lifecycle',
            'PretrainedLifecycleManager': 'pretrained_lifecycle',
            'SnapshotFormat': 'snapshot_exporter',
            'Provenance': 'snapshot_exporter',
            'SnapshotReport': 'snapshot_exporter',
            'SnapshotExporter': 'snapshot_exporter',
        }
        mod_name = module_map.get(name)
        if mod_name:
            try:
                mod = importlib.import_module(f".{mod_name}", __package__)
                return getattr(mod, name)
            except Exception:
                import traceback; import logging
                logging.getLogger('common.L2_0_tools').debug('skip: %s', traceback.format_exc()[-120:])
        
        # 模块热加载器
        if name in ['ModuleHotReloader', 'module_hot_reloader', 
                    'hot_reload_decorator', 'reload_module',
                    'start_hot_reloader', 'stop_hot_reloader']:
            # [修复 2026-08-17 代码内部死引用专项] module.hot.module_hot_reloader
            # 指向不存在模块 → try/except 降级，缺失时返回 None（不崩溃）
            try:
                from .module.hot.module_hot_reloader import (
                    ModuleHotReloader, module_hot_reloader,
                    hot_reload_decorator, reload_module,
                    start_hot_reloader, stop_hot_reloader
                )
            except Exception:
                import traceback
                import logging
                logging.getLogger('common.L2_0_tools').debug(
                    'hot_reloader 不可用: %s',
                    traceback.format_exc()[-120:])
                return None
            return locals()[name]
        
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
