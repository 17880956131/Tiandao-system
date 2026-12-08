# -*- coding: utf-8 -*-
"""训练优化子系统 - 课程学习模块"""

from __future__ import annotations
from common.L3_0_base import BaseModule, UnifiedTrainingLoop

import logging
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

from common.L1_0_definitions.types.training_types import CurriculumEntry, DifficultyLevel

logger = logging.getLogger(__name__)

from common.L2_0_tools.training.optimize import (
    CURRICULUM_PATIENCE,
    CURRICULUM_SUCCESS_RATE_UP,
    CURRICULUM_SUCCESS_RATE_DOWN,
    CURRICULUM_DIFFICULTY_MAX,
    CURRICULUM_WINDOW_SIZE,
)


from common.L2_0_tools.training.optimize import CurriculumScheduler


__all__ = ["CurriculumScheduler"]
