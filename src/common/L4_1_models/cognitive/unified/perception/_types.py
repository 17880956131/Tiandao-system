# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np


@dataclass
class SensorContribution:
    sensor_type: str
    weight: float = 1.0
    quality: float = 1.0
    reliability: float = 1.0
    enabled: bool = True


# [修复 2026-08-17] 原从 loop_components 导入的 LoopState 是 Enum（不可实例化、
# 不可设属性），而 UnifiedPerceptionLoopManager 以 dataclass 方式使用
# （LoopState() + 写入 energy/entropy/drift/stability）→ 本地定义 dataclass。
@dataclass
class LoopState:
    """感知闭环运行时状态（UnifiedPerceptionLoopManager 专用）"""
    energy: float = 0.5
    entropy: float = 0.5
    drift: float = 0.0
    stability: float = 0.0


from common.L1_0_definitions.types.verification_types import VerificationResult
