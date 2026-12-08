# -*- coding: utf-8 -*-
"""PE-Field 视角合成器 — 类型定义（L1 定义层）

从 L4_1_models.transformer.pe.field.view.synthesizer 下沉的纯数据类型，包含：
  - ViewSynthesisResult: 新视角合成结果
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ViewSynthesisResult:
    novel_view: Any = None
    depth_map: Any = None
    source_image: Any = None
    phi: float = 0.0
    theta: float = 0.0
    view_matrix: Any = field(default_factory=lambda: None)
