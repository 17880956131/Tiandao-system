# -*- coding: utf-8 -*-
from __future__ import annotations

import time
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

from common.L3_0_base import BaseModule
from common.L4_0_engines.cognitive.mode.types import CognitiveMode
from common.L4_0_engines.cognitive.context.cognitive_context import CognitiveContext

logger = logging.getLogger(__name__)


from common.L3_0_base.cognitive.strategy.cognitive.strategy.base import BaseCognitiveStrategy  # [P1-cleanup] 去重: 从 canonical 位置导入


from common.L3_0_base.cognitive.strategy.cognitive.strategy.base import DefaultCognitiveStrategy  # [P1-cleanup] 去重: 从 canonical 位置导入


_DEFAULT_REGISTRY = {
    CognitiveMode.MINIMAL,
    CognitiveMode.PREDICTION,
    CognitiveMode.MULTIMODAL,
    CognitiveMode.IIT,
    CognitiveMode.FEDERATED,
}
