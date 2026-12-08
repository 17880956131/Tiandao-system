# -*- coding: utf-8 -*-
"""STC 任务工厂 — 类型定义（L1 定义层）

从 L4_0_engines.stc.tasks.factory 下沉的纯数据类型，包含：
  - TaskTemplate: 任务模板
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class TaskTemplate:
    task_type: Any = None
    default_priority: Any = None
    required_params: list = None
    optional_params: list = None
    description: str = ""
