# -*- coding: utf-8 -*-
"""策略引擎管道 — 类型定义（L1 定义层）

从 L4_0_engines.agents.strategy.core.strategy.engine 下沉的纯数据类型，包含：
  - PipelineStep: 管道步骤
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass
class PipelineStep:
    name: str
    source: str = ""
    action: str = "extract"
    plugin_id: str = ""
    adapter: Optional[Any] = None
    depends_on: List[str] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    condition: 'Any' = None
    enabled: 'Any' = None
    method: 'Any' = None
    priority: 'Any' = None
