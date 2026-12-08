# -*- coding: utf-8 -*-
"""组织权限 — 类型定义（L1 定义层）

从 L4_0_engines.safety.permissions.organization 下沉的纯数据类型，包含：
  - OrganizationPosition: 组织职位
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class OrganizationPosition:
    position_id: str
    position_name: str
    department: str
    permission_level: Any = None
    default_permissions: int = 0
    description: str = ""
