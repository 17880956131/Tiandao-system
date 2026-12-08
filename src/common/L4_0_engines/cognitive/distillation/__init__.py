from __future__ import annotations

from .cognitive_distillation import CognitiveDistillationController
from .alg3.distillation.pipeline import ALG3DistillationPipeline, get_alg3_distillation_pipeline

__all__ = [
    'CognitiveDistillationController',
    'ALG3DistillationPipeline',
    'get_alg3_distillation_pipeline',
]
