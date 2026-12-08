# -*- coding: utf-8 -*-
"""
配置路由服务 — 统一配置文件寻址（兼容层）

注：纯工具实现已下沉到L2层：
    common.L2_0_tools.config.config_router
    本文件只做兼容导入，保持原来的import路径不变
"""
from common.L2_0_tools.config.config_router import (
    get_config_path,
    get_all_config_names,
    add_config_route,
    load_yaml_config,
    _CONFIG_ROUTES,
)

# 保持原来的导出不变，兼容所有import路径
__all__ = [
    "get_config_path",
    "get_all_config_names",
    "add_config_route",
    "load_yaml_config",
    "_CONFIG_ROUTES",
]
