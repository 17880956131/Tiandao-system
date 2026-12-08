# -*- coding: utf-8 -*-
"""子空间类型定义 — L1 定义层版本"""

from __future__ import annotations
from enum import Enum


class SubspaceType(Enum):
    VISUAL = "visual"
    TEXT = "text"
    AUDIO = "audio"
    COGNITIVE = "cognitive"
    MOTOR = "motor"
    TOUCH = "touch"
    UNIFIED = "unified"


__all__ = ["SubspaceType"]
