# -*- coding: utf-8 -*-
"""模型路由任务类型定义 — L1 定义层版本"""

from __future__ import annotations
from enum import Enum


class ModelRouterTaskType(Enum):
    REASONING = "reasoning"
    KNOWLEDGE = "knowledge"
    VISION = "vision"
    LANGUAGE = "language"
    MULTIMODAL = "multimodal"
    PREDICTION = "prediction"
    LEARNING = "learning"
    MEMORY = "memory"
    OTHER = "other"


__all__ = ["ModelRouterTaskType"]