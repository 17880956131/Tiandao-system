# -*- coding: utf-8 -*-
"""L5_0_core 路径常量重导出桥接 — 真实定义在 L1

此模块兼容旧版导入路径 `from common.L5_0_core.path_constants import ...`。
真实实现已迁移到 `common.L1_0_definitions.constants.path_constants`。
新代码请直接从 L1 导入。
"""
from common.L1_0_definitions.constants.path_constants import *  # noqa: F401,F403
from common.L1_0_definitions.constants.path_constants import __all__  # noqa: F401
