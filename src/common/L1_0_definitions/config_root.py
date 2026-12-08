# -*- coding: utf-8 -*-
"""项目级路径根常量（中性，不含品牌字面量）

提供:
1. get_project_root(): 项目根目录（上溯 4 层：L1_0_definitions → common → src → 项目根）
2. get_src_root():     src 源码根（上溯 3 层）

历史说明: 本文件曾携带 MODULE_REGISTRY（含 tiandao.* 品牌包值），
经审计无任何消费者，已于 2026-09-09 移除；模块注册统一走 module_registry YAML。
"""

import os as _os

# ─── 项目根路径 ───
_ABSPATH = _os.path.abspath(__file__)  # .../src/common/L1_0_definitions/config_root.py
_PROJECT_ROOT = _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.dirname(_ABSPATH))))
_SRC_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_ABSPATH)))


def get_project_root() -> str:
    """获取项目根目录"""
    return _PROJECT_ROOT


def get_src_root() -> str:
    """获取 src 源码根目录"""
    return _SRC_ROOT


# ─── 版本信息（从 version.py 统一读取，禁止硬编码）───
from common.L1_0_definitions.version import VERSION as __version__

__all__ = [
    'get_project_root', 'get_src_root',
]
