# -*- coding: utf-8 -*-
"""STC 编排器共享数据类型 — 从 L5_2_services/tiandao/stc/orchestrator.py 下沉"""

from __future__ import annotations

from enum import Enum


class BuildStage(Enum):
    ANALYZE = "analyze"
    DESIGN = "design"
    FABRICATE = "fabricate"
    QUALIFY = "qualify"
    DEPLOY = "deploy"


__all__ = ["BuildStage"]
