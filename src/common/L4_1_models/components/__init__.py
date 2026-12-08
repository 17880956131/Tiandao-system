# -*- coding: utf-8 -*-
"""世界模型集成组件模块 — 扁平化布局

子模块命名规则: domain_filename.py
"""
from .integration.ensemble.integrator import (
    EnsembleStrategy, ModelType, ModelWeight, EnsembleResult,
    L4WMIntegrationEnsemble, OutputEnsemble, ParameterAverager,
    InitializationAverager, EnergyWeightedEnsemble, WorldModelIntegrator,
)

# [Phase 6.5 P3 P4 修复] BaseEnsemble 旧名兼容：
# integrator.py 中两个类已改为继承 L4WMIntegrationEnsemble，
# 但外部（painting loop 等）仍从 component_set 导入 BaseEnsemble，
# 此处保留兼容别名指向基类。
from common.L3_0_base.base.ensemble import BaseEnsemble

__all__ = [
    "EnsembleStrategy", "ModelType", "ModelWeight", "EnsembleResult",
    "BaseEnsemble", "L4WMIntegrationEnsemble", "OutputEnsemble",
    "ParameterAverager", "InitializationAverager", "EnergyWeightedEnsemble",
    "WorldModelIntegrator",
]
