# -*- coding: utf-8 -*-
"""版本对齐 — 类型定义（L1 定义层）

从 L4_0_engines.pipelines.infra.version 下沉的纯数据类型，包含：
  - AlignmentResult: 对齐结果
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


from common.L4_0_engines.language.chinese.multimodal.aligner import AlignmentResult
