# -*- coding: utf-8 -*-
"""屏幕源封装"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time

_logger = get_logger("perception.screen")

# 感知统计数据类