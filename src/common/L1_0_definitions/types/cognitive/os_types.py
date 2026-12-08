# -*- coding: utf-8 -*-
"""认知操作系统层 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.os.layer 下沉的纯数据类型，包含：
  - SystemReport: 系统报告
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

from common.L1_0_definitions.version import VERSION, CODENAME


@dataclass
class SystemReport:
    started_at: float = field(default_factory=time.time)
    version: str = VERSION
    codename: str = CODENAME
    edition: str = ""
    modules_loaded: int = 0
    total_tick: int = 0
    carrier: str = "laptop"
    hardware: Dict[str, Any] = field(default_factory=dict)
    capabilities: List[str] = field(default_factory=list)
    breakthroughs: List[str] = field(default_factory=list)
    pretrained_enabled: bool = False
    learning_mode: str = "realtime"
