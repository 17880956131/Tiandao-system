# -*- coding: utf-8 -*-
"""抽象世界模型（向后兼容层）

AbstractWorldModel 和 AlgorithmType 已统一到 L3_0_base.base.world.model。
本文件保留兼容性，从权威模块重导出（AbstractWorldModel 是真正的抽象接口，
import 后请直接使用 common.L3_0_base.base.world.model.AbstractWorldModel）。
"""

import warnings
warnings.warn(
    "abstract_world_model is deprecated, use AbstractWorldModel from "
    "common.L3_0_base.base.world.model",
    DeprecationWarning,
    stacklevel=2,
)

from common.L3_0_base.base.world.model import AbstractWorldModel, AlgorithmType

__all__ = ["AlgorithmType", "AbstractWorldModel"]
