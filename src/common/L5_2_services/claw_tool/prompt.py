# -*- coding: utf-8 -*-
"""天道工具系统 - 提示词构建器

对应 Claw-Code SystemPromptBuilder + CLAUDE.md
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.version import VERSION

import os
import time
from typing import Any, Dict, List, Optional, Tuple


from common.L4_0_engines.research.claw.tool.system import PromptBuilder
