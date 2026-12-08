# -*- coding: utf-8 -*-
"""
配置驱动的注册入口 - 从配置文件动态注册所有组件
"""

import json
import logging
import importlib
import os
from typing import Dict, List, Any, Optional

from .dependency_manager import L3DependencyManager as DependencyManager
from .central_registry import central_registry
from common.L1_0_definitions.strict_init import handle_init_error

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))),
    "common", "L1_0_definitions", "config", "orchestration.json"
)


def _load_config(config_path: str = None) -> Dict[str, Any]:
    """加载配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    path = config_path or DEFAULT_CONFIG_PATH

    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning(f"配置文件不存在: {path}")
        return {}
    except json.JSONDecodeError as e:
        logger.error(f"配置文件解析失败: {path}, 错误: {e}")
        return {}


def _import_class(module_name: str, class_name: str) -> Optional[Any]:
    """动态导入类

    Args:
        module_name: 模块名
        class_name: 类名

    Returns:
        导入的类，如果失败则返回 None
    """
    try:
        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    except (ImportError, AttributeError) as e:
        logger.error(f"导入类失败: {module_name}.{class_name}, 错误: {e}")
        return None


def _register_component(component_type: str, name: str, entry: Dict[str, Any]):
    """注册单个组件

    Args:
        component_type: 组件类型（service/tool/component/model）
        name: 组件名称
        entry: 组件配置
    """
    module_name = entry.get('module')
    class_name = entry.get('class')

    if not module_name or not class_name:
        logger.warning(f"组件配置不完整: {name}")
        return

    component_class = _import_class(module_name, class_name)
    if component_class is None:
        return

    try:
        if component_type == 'service':
            central_registry.register_service(name, lambda: component_class())
        elif component_type == 'tool':
            tool_instance = component_class()
            central_registry.register_tool(tool_instance)
        elif component_type == 'component':
            central_registry.register_component(name, component_class)
        elif component_type == 'model':
            metadata = entry.get('metadata', {})
            metadata['description'] = entry.get('description', '')
            central_registry.register_model(component_class, name, metadata)

        logger.info(f"成功注册 {component_type}: {name}")
    except Exception as e:  # noqa: BLE001
        handle_init_error("config_registrar_component", e, logger=logger)
        logger.error(f"注册组件失败: {name}, 错误: {e}")


def register_from_config(config_path: str = None):
    """从配置文件注册所有组件

    Args:
        config_path: 配置文件路径

    Returns:
        是否注册成功
    """
    config = _load_config(config_path)

    if not config:
        logger.warning("配置为空，跳过配置驱动注册")
        return False

    dependency_manager = DependencyManager()

    component_types = ['models', 'tools', 'components', 'services']
    all_components = {}

    for component_type in component_types:
        for name, config_entry in config.get(component_type, {}).items():
            if config_entry.get('enabled', True):
                dependencies = config_entry.get('dependencies', [])
                dependency_manager.add_dependency(name, dependencies, component_type)
                all_components[name] = {
                    'type': component_type,
                    'entry': config_entry
                }

    if dependency_manager.has_circular_dependency():
        circular = dependency_manager.get_circular_dependencies()
        logger.warning(f"检测到循环依赖，将按默认顺序注册: {circular}")

    registration_order = dependency_manager.get_dependency_order()

    logger.info(f"注册顺序: {registration_order}")

    for name in registration_order:
        if name in all_components:
            info = all_components[name]
            _register_component(info['type'], name, info['entry'])

    logger.info(f"配置驱动注册完成，共注册 {len(registration_order)} 个组件")

    return True


def get_registration_order(config_path: str = None) -> List[str]:
    """获取注册顺序（仅计算，不实际注册）

    Args:
        config_path: 配置文件路径

    Returns:
        注册顺序列表
    """
    config = _load_config(config_path)

    if not config:
        return []

    dependency_manager = DependencyManager()

    component_types = ['models', 'tools', 'components', 'services']

    for component_type in component_types:
        for name, config_entry in config.get(component_type, {}).items():
            if config_entry.get('enabled', True):
                dependencies = config_entry.get('dependencies', [])
                dependency_manager.add_dependency(name, dependencies, component_type)

    return dependency_manager.get_dependency_order()


def validate_config(config_path: str = None) -> Dict[str, Any]:
    """验证配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        验证结果，包含错误和警告
    """
    config = _load_config(config_path)

    if not config:
        return {
            'valid': False,
            'errors': ['配置文件为空或不存在'],
            'warnings': [],
            'stats': {}
        }

    errors = []
    warnings = []
    stats = {
        'total_services': 0,
        'total_tools': 0,
        'total_components': 0,
        'total_models': 0,
        'enabled_services': 0,
        'enabled_tools': 0,
        'enabled_components': 0,
        'enabled_models': 0
    }

    component_types = {
        'services': '服务',
        'tools': '工具',
        'components': '组件',
        'models': '模型'
    }

    for component_type, display_name in component_types.items():
        items = config.get(component_type, {})
        stats[f'total_{component_type}'] = len(items)

        for name, entry in items.items():
            if not isinstance(entry, dict):
                errors.append(f"{display_name} {name} 的配置不是字典格式")
                continue

            if not entry.get('enabled', True):
                continue

            stats[f'enabled_{component_type}'] += 1

            if not entry.get('module'):
                errors.append(f"{display_name} {name} 缺少 module 字段")
            if not entry.get('class'):
                errors.append(f"{display_name} {name} 缺少 class 字段")

            dependencies = entry.get('dependencies', [])
            if dependencies and not isinstance(dependencies, list):
                errors.append(f"{display_name} {name} 的 dependencies 不是列表格式")

    dependency_manager = DependencyManager()

    for component_type in component_types.keys():
        for name, config_entry in config.get(component_type, {}).items():
            if config_entry.get('enabled', True):
                dependencies = config_entry.get('dependencies', [])
                dependency_manager.add_dependency(name, dependencies, component_type)

    if dependency_manager.has_circular_dependency():
        circular = dependency_manager.get_circular_dependencies()
        warnings.append(f"检测到循环依赖: {circular}")

    return {
        'valid': len(errors) == 0,
        'errors': errors,
        'warnings': warnings,
        'stats': stats
    }