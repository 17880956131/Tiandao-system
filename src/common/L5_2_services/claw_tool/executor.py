# -*- coding: utf-8 -*-
"""天道工具系统 - 沙箱执行器

对应 Claw-Code sandbox.rs + bash.rs
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import os
import subprocess
import tempfile
import time
from typing import Any, Dict, Optional

from common.L1_0_definitions.types.computing.precision_types import PrecisionLevel
from common.L1_0_definitions.types.knowledge_graph.executor_types import ComputeNode
from common.L4_0_engines.knowledge.graph.executor import (
    GraphExecutor,
    GraphMemoryPlanner,
    LlamaPatternsEngine,
    PrecisionAdapter,
    SamplerPipeline,
)


from common.L4_0_engines.research.claw.tool.system import SandboxRunner


def get_llama_engine():
    return LlamaPatternsEngine()
