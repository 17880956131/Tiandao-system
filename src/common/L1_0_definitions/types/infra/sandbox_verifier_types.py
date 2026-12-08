# -*- coding: utf-8 -*-
"""沙箱验证器 — 类型定义（L1 定义层）

从 L4_0_engines.infra.sandbox.verifier 下沉的纯数据类型，包含：
  - SingleRunResult: 单次运行结果
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SingleRunResult:
    run_id: int
    success: bool
    output: Any = None
    error: str = ""
    duration_ms: float = 0.0
    verdict: str = ""
