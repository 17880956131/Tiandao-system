# -*- coding: utf-8 -*-
"""感知模式定义"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import time
from dataclasses import dataclass, field

_logger = get_logger("perception.modes")

# 感知模式枚举