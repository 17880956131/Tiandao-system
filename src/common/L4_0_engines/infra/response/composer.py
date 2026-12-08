# -*- coding: utf-8 -*-
"""
ResponseComposer — 动作解释生成器

职责:
  - 从总线读取 action + cognitive_matrix
  - 生成结构化解释 dict

原则: 只读总线, 只输出 dict
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import numpy as np
from typing import Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from common.L4_0_engines.cognitive.context.cognitive.state.bus import CognitiveStateBus

from common.L4_0_engines.infra.component_set.component_registry import component


from common.L3_0_base.models_cognitive.response_composer import ResponseComposer


__all__ = ["ResponseComposer"]
