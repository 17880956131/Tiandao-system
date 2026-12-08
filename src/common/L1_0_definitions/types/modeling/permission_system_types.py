# -*- coding: utf-8 -*-
"""权限系统 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.protocol.permission_system 下沉的纯数据类型，包含：
  - SandboxRule: 沙箱规则
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class SandboxRule:
    permission_name: str
    file_path: Optional[str] = None
    network_url: Optional[str] = None
    command: Optional[str] = None
    tool_name: Optional[str] = None
