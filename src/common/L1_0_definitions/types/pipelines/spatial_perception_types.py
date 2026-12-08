# -*- coding: utf-8 -*-
"""空间感知 — 类型定义（L1 定义层）

从 L4_0_engines.pipelines.spatial.perception 下沉的纯数据类型，包含：
  - PerceptionResult: 感知结果
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time


from common.L4_0_engines.research.spatialclaw.kernel import PerceptionResult
