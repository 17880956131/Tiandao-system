# -*- coding: utf-8 -*-
"""LanguageGenerationMixin — 转发占位（P585 S0：C 类训练 Mixin 下沉归位）。

真实实现已下沉至共享层 ``common.L3_0_base.mixins.trainer.language_generation_mixin``；
本文件仅 re-export，保持既有 import 路径兼容
（WholeBrainTrainingEngine 动态注册表加载 + 顶部静态导入均不破）。
"""
from common.L3_0_base.mixins.trainer.language_generation_mixin import LanguageGenerationMixin  # noqa: F401

__all__ = ["LanguageGenerationMixin"]
