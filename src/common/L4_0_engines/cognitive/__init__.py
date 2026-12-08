# -*- coding: utf-8 -*-
"""认知模块 - 统一动态路径配置

按模块化设计规范组织：
  1. 主文件夹 cognitive/
  2. 子模块按功能分组到子目录
  3. 通过本配置文件统一导入，防止循环依赖

子模块列表:
  - core.py              核心认知处理器
  - cognitive_loop.py    认知循环
  - cognitive_loop_types.py  认知循环类型
"""

import os as _os
import logging as _logging

_logger = _logging.getLogger(__name__)

_MODULE_DIR = _os.path.dirname(_os.path.abspath(__file__))
_PACKAGE_NAME = 'common.L4_0_engines.cognitive'

_SUB_MODULES = {
    'core': ('core', ['CognitiveCore']),
    'loop': ('cognitive_loop', ['CognitiveLoop']),
    'cognitive_loop_types': ('cognitive_loop_types', []),
    'resource_meter': ('resource_meter', ['ResourceMeter']),
}

_SUB_PACKAGES = [
    'wave_monitor',
    'language.consciousness',
    'perception_space',
    'perception_loop',
    'hilbert',
    'consciousness',
    'perception',
    'strategy',
    'integrations',
    'memory',
    'reasoning',
    'kernel',
    'nlg',
    'distillation',
    'fitness',
    'enhancements',
    'filters',
    'mode',
    'modulators',
    'processor',
    'convergence',
    'orchestrators',
    'validator',
    'metrics',
    'streaming',
    'tracking',
    'benchmark',
    'commercial',
    'evolution',
    'auditor',
    'federated',
    'os',
    'pe_field',
    'pipeline',
    'architecture',
    'profile',
    'cognitive_attention',
    'context',
    'concepts',
    'curiosity',
    'dream',
    'field_energy',
    'healing',
    'imagination',
    'introspection',
    'meditation',
    'security',
    'tianlao',
]


def _import_submodule(alias):
    if alias not in _SUB_MODULES:
        raise ImportError(f"未知子模块: {alias}")
    filename, symbols = _SUB_MODULES[alias]
    module_path = f"{_PACKAGE_NAME}.{filename}"
    try:
        mod = __import__(module_path, fromlist=symbols)
        return mod, symbols
    except ImportError as e:
        raise


def _import_subpackage(name):
    if name not in _SUB_PACKAGES:
        raise ImportError(f"未知子包: {name}")
    package_path = f"{_PACKAGE_NAME}.{name}"
    try:
        return __import__(package_path, fromlist=['*'])
    except ImportError as e:
        raise


def get_submodule(alias):
    """获取子模块实例（懒加载）"""
    mod, _ = _import_submodule(alias)
    return mod


def get_subpackage(name):
    """获取子包实例（懒加载）"""
    return _import_subpackage(name)


def list_submodules():
    result = {}
    for alias, (filename, symbols) in _SUB_MODULES.items():
        result[alias] = {
            'file': f"{filename}.py",
            'exports': symbols,
            'full_path': _os.path.join(_MODULE_DIR, f"{filename}.py")
        }
    return result


def list_subpackages():
    result = {}
    for name in _SUB_PACKAGES:
        dir_name = name.replace('.', os.sep)
        result[name] = {
            'directory': dir_name,
            'full_path': _os.path.join(_MODULE_DIR, dir_name)
        }
    return result


def get_module_info():
    return {
        'package': _PACKAGE_NAME,
        'directory': _MODULE_DIR,
        'submodules': list(_SUB_MODULES.keys()),
        'subpackages': _SUB_PACKAGES,
        'total_submodules': len(_SUB_MODULES),
        'total_subpackages': len(_SUB_PACKAGES),
    }


def __getattr__(name):
    if name in _SUB_MODULES:
        mod, symbols = _import_submodule(name)
        if symbols:
            return getattr(mod, symbols[0])
        return mod
    if name in _SUB_PACKAGES:
        return _import_subpackage(name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


try:
    _mod, _syms = _import_submodule('core')
    CognitiveCore = getattr(_mod, 'CognitiveCore')
except ImportError as e:
    _logger.debug("__init__ 执行失败: %s", e)
    CognitiveCore = None


__all__ = [
    'CognitiveCore',
    'get_submodule', 'list_submodules',
    'get_subpackage', 'list_subpackages',
    'get_module_info',
]