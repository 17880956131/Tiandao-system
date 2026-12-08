# -*- coding: utf-8 -*-
"""
TiandaoSystem 初始化阶段 Mixin — 聚合入口

从 tiandao_system.py 中提取 Phase1/Phase2 初始化逻辑以控制文件行数。
具体实现拆分到 4 个子 Mixin：
  - Phase1InitMixin: phase1_init_mixin.py（最小同步路径+通讯机制+C4激活）
  - Phase2InitMixin: phase2_init_mixin.py（全脑模型构建+胼胝体注册+降级回退）
  - EnsureSystemsMixin: ensure_systems_mixin.py（18 个 _ensure_system_* 方法）
  - PostInitMixin: post_init_mixin.py（运行后初始化+P74 激活报告）

模块级全局变量（_round_table / _corpus_callosum / _c4_systems / _c4_security_chain）
定义在 init_globals.py，主文件与子 Mixin 均从该模块单向导入（避免循环依赖）。
拆分日期: 2026-10-08
"""
from __future__ import annotations

# 单向依赖 init_globals：模块级变量 + get_c4_system / get_c4_security_chain
# （re-export 以兼容外部 from whole_brain_system_init import get_c4_security_chain）
from common.L5_1_system.init_globals import (  # noqa: F401
    _corpus_callosum,
    _c4_security_chain,
    _c4_systems,
    _logger,
    _round_table,
    get_c4_security_chain,
    get_c4_system,
)
from common.L5_1_system.phase1_init_mixin import Phase1InitMixin
from common.L5_1_system.phase2_init_mixin import Phase2InitMixin
from common.L5_1_system.ensure_systems_mixin import EnsureSystemsMixin
from common.L5_1_system.post_init_mixin import PostInitMixin


class WholeBrainSystemInitMixin(
    Phase1InitMixin,
    Phase2InitMixin,
    EnsureSystemsMixin,
    PostInitMixin,
):
    """(P37 审计：TiandaoSystem初始化阶段Mixin聚合入口。

    具体实现拆分到 4 个子 Mixin：
      - Phase1InitMixin: Phase1 初始化（最小同步路径+通讯机制+C4激活）
      - Phase2InitMixin: Phase2 初始化（全脑模型构建+胼胝体注册+降级回退）
      - EnsureSystemsMixin: 系统确保（18 个 _ensure_system_* 方法）
      - PostInitMixin: Post-init（运行后初始化+P74 激活报告）
    )"""

    pass
