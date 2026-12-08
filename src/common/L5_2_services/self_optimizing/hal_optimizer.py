# -*- coding: utf-8 -*-
"""自优化HAL - 遗传算法优化器

HALTuner: 遗传算法参数搜索
GAGeneration: 进化代际记录
"""
from __future__ import annotations
from .base import SelfOptimizingBase

import time
import math
import random
import logging
from dataclasses import dataclass
from typing import Dict, Optional, Any, List, Tuple

from .types import HardwareFingerprint
from .hal_core import HALParameterSpace
from common.L1_0_definitions.types.self_optimizing.hal_optimizer_types import GAGeneration


from common.L4_0_engines.evolution.self_improve.self.optimizing.hal import HALTuner


__all__ = ["HALTuner", "GAGeneration"]
