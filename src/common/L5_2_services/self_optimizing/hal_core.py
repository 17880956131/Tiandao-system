# -*- coding: utf-8 -*-
"""HAL 参数空间核心实现"""
from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.self_optimizing.hal_core_types import ParamType


from common.L4_0_engines.evolution.self_improve.self.optimizing._types import HALParameter  # [P1-cleanup] 去重: 从 canonical 位置导入


from common.L4_0_engines.evolution.self_improve.self.optimizing.hal import HALParameterSpace  # [P1-cleanup] 去重: 从 canonical 位置导入


__all__ = ["ParamType", "HALParameter", "HALParameterSpace"]