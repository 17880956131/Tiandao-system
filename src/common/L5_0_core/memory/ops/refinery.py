# -*- coding: utf-8 -*-
from __future__ import annotations
r"""记忆精炼器 — re-export 桥接壳（向后兼容）

原实现已下沉到 L4（纯算法，与 MemoryCleaner 同级）：
  common.L4_0_engines.memory.refinery

保留本文件仅为向下兼容。新代码请直接 import L4 路径。
"""

from common.L4_0_engines.memory.refinery import (  # noqa: F401 — re-export
    MemoryRefinery,
    RefineryReport,
    MemoryRecord,
    refine_memories_on_startup,
    MEMORY_DIR,
    MEMORY_ARCHIVE,
    PRUNE_MIN_SCORE,
    PRUNE_MAX_KEEP,
    DISTILL_WINDOW_SEC,
    DISTILL_SIMILARITY_THRESHOLD,
)

__all__ = [
    "MemoryRefinery",
    "RefineryReport",
    "MemoryRecord",
    "refine_memories_on_startup",
]
