# -*- coding: utf-8 -*-
"""天道微型训练工具集 - 混合精度训练"""
import math
import numpy as np
from typing import Any, Callable, Dict


from common.L3_0_base import BaseModule
from common.L2_0_tools.micro_utils import MixedPrecisionWrapper  # [P1-cleanup] 去重: 从 canonical 位置导入


__all__ = ["MixedPrecisionWrapper"]
