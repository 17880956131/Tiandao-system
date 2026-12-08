# -*- coding: utf-8 -*-
"""意识守护 — 类型定义（L1 定义层）

P2-7: 移除 L1→L5 (whole_brain) 金字塔违例导入。
ConsciousnessMetrics 在 L5 层定义，L1 层不应直接导入。
需要时使用 TYPE_CHECKING 或延迟导入。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from whole_brain.consciousness.metrics import ConsciousnessMetrics  # noqa: F401