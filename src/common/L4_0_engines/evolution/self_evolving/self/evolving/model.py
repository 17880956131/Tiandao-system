# -*- coding: utf-8 -*-
"""
[兼容性重定向] 自组装语言模型组件

语言模型组件（SelfAssemblingModel，脑区13 language_system 的组件）已迁移到
common.L4_0_engines.modeling.SelfAssemblingModel。
此文件保留向后兼容，从新位置重导出。

注：主模型 = 全脑认知意识模型(WB-CCM)，包含22脑区129组件。
    SelfAssemblingModel 只是脑区13(language_system)的一个组件，不是主模型。
    全脑模型的唯一装配入口是 DynamicBrainAssembler。
"""
import logging as _logging

_logger = _logging.getLogger("SelfEvolving")

from common.L4_0_engines.modeling import SelfAssemblingModel  # noqa: F401

_logger.debug(
    "SelfAssemblingModel 已迁移到 common.L4_0_engines.modeling，"
    "当前为向后兼容重定向"
)

__all__ = ["SelfAssemblingModel"]
