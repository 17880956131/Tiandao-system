# -*- coding: utf-8 -*-
"""
统一词汇管理器训练器 — 薄壳

正本: common/L4_0_engines/infra/unified/vocabulary/manager.py
L5 扩展: 基类从 BaseModule 换为 UnifiedTrainingLoop

整改记录:
  - 2026-07-09: 97.1% 重复 L4 版本，改为薄壳继承
"""
from __future__ import annotations

from common.L3_0_base import UnifiedTrainingLoop
from common.L4_0_engines.infra.unified.vocabulary.manager import (
    OfflineDistiller as _OfflineDistiller,
    VocabManagerModelRegistry as _ModelRegistry,
    UnifiedVocabularyManager as _UnifiedVocabularyManager,
    VocabConflictResolution,
    LicenseTier,
    ModelMeta,
    SoftLabelBatch,
)


from common.L4_0_engines.infra.unified.vocabulary.manager import OfflineDistiller


class VocabTrainerModelReg(UnifiedTrainingLoop, _ModelRegistry):
    """模型注册表 — 服务层薄壳"""
    pass


    def register_model(self, *args, **kwargs):
        pass

from common.L4_0_engines.infra.unified.vocabulary.manager import UnifiedVocabularyManager


__all__ = [
    "OfflineDistiller",
    "UnifiedVocabularyManager",
    "VocabConflictResolution",
    "LicenseTier",
    "ModelMeta",
    "SoftLabelBatch",
]

def get_physical_trainer(*args, **kwargs):
    from common.L4_0_engines.infra.training.physical.data_trainer import get_physical_trainer as _real_get_physical_trainer
    return _real_get_physical_trainer(*args, **kwargs)
