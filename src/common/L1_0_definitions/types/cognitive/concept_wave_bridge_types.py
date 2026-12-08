# -*- coding: utf-8 -*-
"""概念波桥接 — 类型定义（L1 定义层）

从 L4_0_engines.cognitive.integrations.bridges.concept.wave 下沉的纯数据类型，包含：
  - WavePipelineOutput: 概念波管线输出
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class WavePipelineOutput:
    concept: str
    wave: Any = None
    language: str = ""
    voice_params: Dict[str, Any] = None
    elapsed_us: float = 0.0
    diagnosis: str = ""
