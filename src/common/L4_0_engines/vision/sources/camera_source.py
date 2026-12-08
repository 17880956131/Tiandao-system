# -*- coding: utf-8 -*-
"""摄像头源封装"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time

_logger = get_logger("perception.camera")


from common.L1_0_definitions.types.pipelines.perception.mode import PerceptionMode

