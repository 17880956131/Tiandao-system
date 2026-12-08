# -*- coding: utf-8 -*-
"""[品牌兼容 shim] 原 common.L5_1_system.tiandao_system —— 真实实现已迁移至
common.L5_1_system.whole_brain_system（规范类名 WholeBrainSystem）。
新代码请直接 import 规范路径；本 shim 仅为历史引用保持兼容。"""
from common.L5_1_system.whole_brain_system import *  # noqa: F401,F403
from common.L5_1_system.whole_brain_system import (  # noqa: F401
    WholeBrainSystem, TiandaoSystem,
)
