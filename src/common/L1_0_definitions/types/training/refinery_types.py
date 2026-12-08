# -*- coding: utf-8 -*-
"""权重精炼类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


from common.L1_0_definitions.types.infra.refine_pipeline_types import RefineConfig


@dataclass
class TriggerDecision:
    should_run: bool
    reason: str
    cron_match: bool = True
    idle_match: bool = True
    backlog_match: bool = True


__all__ = ["RefineConfig", "TriggerDecision"]


# 域前缀别名 — 消除与 infra/refine_pipeline_types 的命名歧义
TrainingRefineConfig = RefineConfig