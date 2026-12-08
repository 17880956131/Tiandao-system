# -*- coding: utf-8 -*-
"""工作流自优化 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.workflow.self.optimization 下沉的纯数据类型，包含：
  - OptimizedParameters: 优化后的参数
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class OptimizedParameters:
    workflow_name: str
    parameters: Dict[str, Any]
    confidence: float
    source_records: List[str]
    optimized_at: float
    version: int
