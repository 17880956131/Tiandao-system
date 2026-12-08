# -*- coding: utf-8 -*-
"""自优化HAL - 硬件经验数据库

HardwareExperienceDB: 存储GPS签名→最优参数映射，支持元学习预测
"""
from __future__ import annotations
from .base import SelfOptimizingBase

import time
import json
from pathlib import Path
from typing import Dict, Optional, Any, List

from .types import HardwareFingerprint


from common.L4_0_engines.evolution.self_improve.self.optimizing.hal import HardwareExperienceDB  # [P1-cleanup] 去重: 从 canonical 位置导入


__all__ = ["HardwareExperienceDB"]
