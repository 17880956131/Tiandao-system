# -*- coding: utf-8 -*-
import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Tuple, Optional


class ImageModality(Enum):
    """视觉模态类型"""
    RGB = "rgb"
    GRAYSCALE = "grayscale"
    EDGE = "edge"


from common.L1_0_definitions.types.cognitive.arch.types import ProcessingResult
