# -*- coding: utf-8 -*-
"""训练优化子包 — 课程学习 + 知识蒸馏"""

from .curriculum import CurriculumScheduler
from .distiller import KnowledgeDistiller

__all__ = [
    "CurriculumScheduler",
    "KnowledgeDistiller",
]