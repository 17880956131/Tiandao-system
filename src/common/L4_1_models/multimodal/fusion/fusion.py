# -*- coding: utf-8 -*-
"""
多模态融合 — 重导出真实实现

从 common.L4_1_models.multimodal 重新导出 MultimodalFusion 和 UnifiedMultimodalSystem。
"""

import importlib
_mm_mod = importlib.import_module("common.L4_1_models.matrix.variants.multimodal")
MultimodalFusion = getattr(_mm_mod, "MultimodalFusion")
# [修复 2026-08-17 代码内部死引用专项]
# matrix.variants.multimodal 无 UnifiedMultimodalSystem 属性；真实类定义于
# common.L4_1_models.multimodal 包 __init__（本包导入链中已先行定义，
# 复用部分初始化的包对象可避免循环导入）。
import common.L4_1_models.multimodal as _mm_pkg
UnifiedMultimodalSystem = _mm_pkg.UnifiedMultimodalSystem
FusionStrategy = getattr(_mm_mod, "FusionStrategy")
FusionResult = getattr(_mm_mod, "FusionResult")
ModalityData = getattr(_mm_mod, "ModalityData")
ModalityType = getattr(_mm_mod, "ModalityType")
get_multimodal_system = getattr(_mm_mod, "get_multimodal_system")

from types import SimpleNamespace


def get_multimodal_fusion():
    """
    工厂函数 — _system_mount.yaml init_method 入口。

    sub: mind_map, concept_graph — 由认知系统动态注入。
    """
    system = get_multimodal_system()
    return SimpleNamespace(
        fusion=system,
        multimodal_system=system,
        mind_map=None,      # 由认知模块动态注入
        concept_graph=None, # 由知识图谱动态注入
    )


__all__ = [
    "MultimodalFusion", "UnifiedMultimodalSystem",
    "FusionStrategy", "FusionResult", "ModalityData", "ModalityType",
    "get_multimodal_fusion", "get_multimodal_system",
]
