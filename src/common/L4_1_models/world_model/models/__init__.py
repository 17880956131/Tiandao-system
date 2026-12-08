# -*- coding: utf-8 -*-
"""
世界模型实现模块 - 融入杨立昆JEPA和能量模型思想
"""

from .unified import UnifiedWorldModel
from .specialized import VisionWorldModel, AlignedWorldModel, PhysicsPDEWorldModel, PDEWorldModel, PDEWorldModelSpecialized
from .lecun.world.model import LecunWorldModel, JEPAWorldModel
from .closed.loop.world.model import ClosedLoopWorldModel, CognitiveCoreAdapter
from .simplified_model import SimplifiedWorldModel, LightweightWorldModel, FastWorldModel

__all__ = [
    'UnifiedWorldModel',
    'VisionWorldModel',
    'AlignedWorldModel',
    'PhysicsPDEWorldModel',
    'PDEWorldModel',
    'PDEWorldModelSpecialized',
    'LecunWorldModel',
    'JEPAWorldModel',
    'ClosedLoopWorldModel',
    'CognitiveCoreAdapter',
    'SimplifiedWorldModel',
    'LightweightWorldModel',
    'FastWorldModel',
]
