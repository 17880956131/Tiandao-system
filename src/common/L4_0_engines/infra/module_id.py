# -*- coding: utf-8 -*-
"""[FORWARD] 原位置转发层 (status: forward)

真实现已下沉到共享层:
    common.L3_0_base.base.registry.module_id

本文件仅 re-export，保持既有 import 路径向后兼容，不得在此写业务逻辑。
下沉依据: P585 S0 — C 类跨域基础设施不进训练图，下沉 L3_0_base 共享层复用。
"""
from __future__ import annotations

from common.L3_0_base.base.registry.module_id import *  # noqa: F401,F403
from common.L3_0_base.base.registry.module_id import (  # noqa: F401
    ModuleType,
    ModuleInfo,
    MID,
    FUNCTION_ALIASES,
    ModuleIdRegistry,
    get_registry,
    mid_register,
    mid_import,
    ModuleIDPathFinder,
    install_module_id_importer,
    uninstall_module_id_importer,
    archive_module,
    redirect_module,
)

__all__ = [
    'ModuleType',
    'ModuleInfo',
    'MID',
    'FUNCTION_ALIASES',
    'ModuleIdRegistry',
    'get_registry',
    'mid_register',
    'mid_import',
    'ModuleIDPathFinder',
    'install_module_id_importer',
    'uninstall_module_id_importer',
    'archive_module',
    'redirect_module',
]
