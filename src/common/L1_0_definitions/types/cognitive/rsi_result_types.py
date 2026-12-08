# -*- coding: utf-8 -*-
"""递归自进化 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.recursive.self.improver 下沉的纯数据类型，包含：
  - RSIResult: RSI 自进化结果
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class RSIResult:
    triggered: bool = False
    reason: str = ""
    generations_run: int = 0
    original_modules: int = 0
    best_modules: int = 0
    best_score: float = 0.0
    improvement: float = 0.0
    candidate_exported: str = ""
    elapsed_s: float = 0.0
    hilbert_projection: Optional[Any] = None
