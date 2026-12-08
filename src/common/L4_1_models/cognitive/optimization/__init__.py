# -*- coding: utf-8 -*-
"""优化层 — 量化优化、联合加速、模型融合、外部教导"""

from common.L4_1_models.cognitive.optimization.turboquant_optimizer import TurboQuantMemoryOptimizer
from common.L4_1_models.cognitive.optimization.joint_accelerator import BranchHint
from common.L4_1_models.cognitive.optimization.model_fusion import (
    FusionResult, ModelInfo, FusionStrategy, ModelFusion,
)
from common.L4_1_models.cognitive.optimization.external_teacher import (
    TeacherGuidance, ExternalTeacher, TeacherGuidedVerification,
)

__all__ = [
    "TurboQuantMemoryOptimizer",
    "BranchHint",
    "FusionResult", "ModelInfo", "FusionStrategy", "ModelFusion",
    "TeacherGuidance", "ExternalTeacher", "TeacherGuidedVerification",
]
