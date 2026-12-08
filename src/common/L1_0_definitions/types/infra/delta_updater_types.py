# -*- coding: utf-8 -*-
"""增量更新器 — 类型定义（L1 定义层）

从 L4_0_engines.infra.updates.delta_updater 下沉的纯数据类型，包含：
  - DeltaItem: 增量条目
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class DeltaItem:
    channel: str
    module_name: str
    old_version: str
    new_version: str
    delta_bytes: int
    sha256: str
    metadata: Dict[str, Any] = field(default_factory=dict)
