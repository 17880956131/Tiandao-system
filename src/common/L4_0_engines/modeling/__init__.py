# -*- coding: utf-8 -*-
"""
common.L4_0_engines.modeling — 语言模型组件入口

注：主模型 = 全脑认知意识模型(WB-CCM)，包含22脑区129组件。
SelfAssemblingModel 只是脑区13(language_system)的一个组件，不是主模型。
全脑模型的唯一装配入口是 DynamicBrainAssembler。

对外重导出所有子模块中的关键模型类。
新增模型时在此追加 re-export 即可。
"""
from common.L4_0_engines.modeling.self.assembling.model import SelfAssemblingModel  # noqa: F401

__all__ = ["SelfAssemblingModel"]
