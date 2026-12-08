"""
意识连续性记忆组件 — 状态快照

模块职责:
  - ConsciousStateSnapshot  认知状态全貌快照（保存/恢复）

依赖:
  - consciousness_continuity_types: SNAPSHOT_DIR
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import importlib
_utils_mod = importlib.import_module("common.L4_0_engines.cognitive.consciousness.variants._utils")
SNAPSHOT_DIR = getattr(_utils_mod, "_SNAPSHOT_DIR", ".snapshots")

logger = logging.getLogger(__name__)


from common.L4_0_engines.cognitive.consciousness.variants._types import ConsciousStateSnapshot


__all__ = [
    "ConsciousStateSnapshot",
]
