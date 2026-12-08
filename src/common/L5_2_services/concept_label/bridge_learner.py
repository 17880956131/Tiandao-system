"""
概念标签桥接 — 中文标签学习器子模块

ChineseLabelLearner: 通过少样本交互建立中文标签→概念映射
三种学习模式: 直接教学、交互确认、批量预载
"""
from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple

from .base import ConceptLabelBase
from common.L1_0_definitions.types.concept.label_types import LearningEpisode
from common.L4_0_engines.cognitive.integrations.bridges.concept.label import ConceptLabelRegistry


logger = logging.getLogger(__name__)


from common.L4_0_engines.cognitive.integrations.bridges.concept.label import ChineseLabelLearner  # [P1-cleanup] 去重: 从 canonical 位置导入


__all__ = ["ChineseLabelLearner"]
