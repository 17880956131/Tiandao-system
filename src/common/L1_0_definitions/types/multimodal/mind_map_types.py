# -*- coding: utf-8 -*-
"""多模态思维导图增强融合 — 类型定义（L1 定义层）

从 L4_1_models.multimodal.mind.map.enhanced.fusion 下沉的纯数据类型，包含：
  - MindNode: 思维导图节点
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class MindNode:
    id: int
    name: str
    node_type: str = "concept"
    children: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
