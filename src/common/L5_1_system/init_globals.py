# -*- coding: utf-8 -*-
"""TiandaoSystem 初始化阶段的全局状态变量。

独立模块，无循环依赖风险。主文件 whole_brain_system_init.py 和
各子 Mixin 均从此模块访问/修改全局状态。

设计说明：
  - 模块级 global 变量（_round_table / _corpus_callosum / _c4_systems /
    _c4_security_chain）集中在本文件，避免主文件与子 Mixin 互相 import
    形成循环依赖（违反 L3 单向依赖规则）。
  - 子 Mixin 通过 `import common.L5_1_system.init_globals as _g` +
    `_g._round_table = ...` 访问/修改变量，Python 模块属性是全局共享的。

创建日期: 2026-10-08（从 whole_brain_system_init.py 拆分）
"""
from __future__ import annotations

import logging

# ──────────────────────────────────────────────────────────────────
# 通讯机制模块级变量（从 tiandao_system.py 迁移）
# ──────────────────────────────────────────────────────────────────
_round_table = None
_corpus_callosum = None

# ──────────────────────────────────────────────────────────────────
# P2: C4 业务系统实例 + 安全链
# ──────────────────────────────────────────────────────────────────
_c4_systems: dict = {}
_c4_security_chain = None

_logger = logging.getLogger(__name__)


def get_c4_system(name: str):
    """获取已激活的 C4 业务系统实例（fail_soft: 未激活返回 None）"""
    return _c4_systems.get(name)


def get_c4_security_chain():
    """获取 C4 五环安全链实例（未激活返回 None）"""
    return _c4_security_chain
