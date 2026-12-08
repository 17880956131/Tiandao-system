# -*- coding: utf-8 -*-
"""空间生成 — 类型定义（L1 定义层）

从 L4_0_engines.pipelines.spatial.generation 下沉的纯数据类型，包含：
  - GenerationResult: 生成结果
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import time


@dataclass
class GenerationResult:
    scene_type: str = ""
    generated_embedding: Optional[Any] = None
    world_trajectory: Optional[Any] = None
    mesh_data: Dict[str, Any] = field(default_factory=dict)
    spatial_layout: Dict[str, Any] = field(default_factory=dict)
    consistency_score: float = 0.5
    timestamp: float = field(default_factory=time.time)
