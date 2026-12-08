# -*- coding: utf-8 -*-
"""
neural.subspace — 子空间系统

包含通用子空间统一表征系统和子空间对齐器。
"""

from .universal import (
    SubspaceType,
    UniversalSubspace,
    SubspaceProjector,
    KnowledgeTransferEngine,
    get_global_subspace,
)
from .alignment import SubspaceAlignment

__all__ = [
    'SubspaceType',
    'UniversalSubspace',
    'SubspaceProjector',
    'KnowledgeTransferEngine',
    'get_global_subspace',
    'SubspaceAlignment',
]
