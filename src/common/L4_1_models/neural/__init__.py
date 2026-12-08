# -*- coding: utf-8 -*-
"""
Neural models package

包含各种神经网络模型和通用子空间系统
"""

from .subspace.universal import (
    SubspaceType,
    UniversalSubspace,
    SubspaceProjector,
    KnowledgeTransferEngine,
    get_global_subspace
)
from .subspace.alignment import SubspaceAlignment
from .model.subspace.integration import (
    SubspaceIntegratedModel,
    MultiModelSubspaceFusion,
    ModelEnsembleWithSubspace,
    integrate_model_with_subspace,
    create_subspace_ensemble
)
from .architectures.cnn import CNN
from .architectures.rnn import RNN

__all__ = [
    'SubspaceType',
    'UniversalSubspace',
    'SubspaceProjector',
    'KnowledgeTransferEngine',
    'SubspaceAlignment',
    'SubspaceIntegratedModel',
    'MultiModelSubspaceFusion',
    'ModelEnsembleWithSubspace',
    'create_subspace_ensemble',
    'integrate_model_with_subspace',
    'get_global_subspace',
    'CNN',
    'RNN',
]


# 动态导入支持 (PEP 562)
from common.L3_0_base.base.singleton.singleton import LazyModuleLoader


def __getattr__(name):
    """延迟加载子模块"""
    return LazyModuleLoader.submodule_getattr(__name__, name)
