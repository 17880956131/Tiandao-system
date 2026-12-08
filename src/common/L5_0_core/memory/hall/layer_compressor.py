# -*- coding: utf-8 -*-
"""memory_hall_layer compressor - AAAK压缩引擎"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import re
import uuid
from typing import Dict, List

from common.L5_0_core.memory.hall.layer import Closet


from common.L5_0_core.memory.hall.layer import AAAKCompressor  # [P1-cleanup] 去重: 从 canonical 位置导入


__all__ = ["AAAKCompressor"]
