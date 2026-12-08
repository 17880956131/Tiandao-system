# -*- coding: utf-8 -*-
"""[品牌兼容 shim] 原 common.L5_1_system.tiandao_system_init —— 真实实现已迁移至
common.L5_1_system.whole_brain_system_init（mixin WholeBrainSystemInitMixin）。
新代码请直接 import 规范路径；本 shim 仅为历史引用保持兼容。"""
from common.L5_1_system.whole_brain_system_init import *  # noqa: F401,F403
from common.L5_1_system.whole_brain_system_init import (  # noqa: F401
    WholeBrainSystemInitMixin, get_c4_system, get_c4_security_chain,
)
